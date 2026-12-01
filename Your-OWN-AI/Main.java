import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BiFunction;

public class Main {
    static final int DIMS = 16;

    record VectorItem(int id, String metadata, String category, float[] emb) {}
    record Hit(float distance, int id) {}

    interface DistFn extends BiFunction<float[], float[], Float> {}

    static float euclidean(float[] a, float[] b) {
        float s = 0;
        for (int i = 0; i < a.length; i++) { float d = a[i] - b[i]; s += d * d; }
        return (float) Math.sqrt(s);
    }

    static float cosine(float[] a, float[] b) {
        float dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
        }
        if (na < 1e-9f || nb < 1e-9f) return 1;
        return 1 - dot / ((float) Math.sqrt(na) * (float) Math.sqrt(nb));
    }

    static float manhattan(float[] a, float[] b) {
        float s = 0;
        for (int i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
        return s;
    }

    static DistFn distance(String metric) {
        if ("cosine".equals(metric)) return Main::cosine;
        if ("manhattan".equals(metric)) return Main::manhattan;
        return Main::euclidean;
    }

    static class BruteForce {
        final List<VectorItem> items = new ArrayList<>();
        synchronized void insert(VectorItem v) { items.add(v); }
        synchronized void remove(int id) { items.removeIf(v -> v.id() == id); }
        synchronized List<Hit> knn(float[] q, int k, DistFn dist) {
            List<Hit> r = new ArrayList<>();
            for (VectorItem v : items) r.add(new Hit(dist.apply(q, v.emb()), v.id()));
            r.sort(Comparator.comparingDouble(Hit::distance).thenComparingInt(Hit::id));
            return r.subList(0, Math.min(k, r.size()));
        }
    }

    static class KDNode {
        VectorItem item;
        KDNode left, right;
        KDNode(VectorItem item) { this.item = item; }
    }

    static class KDTree {
        KDNode root;
        final int dims;
        KDTree(int dims) { this.dims = dims; }

        KDNode insert(KDNode n, VectorItem v, int depth) {
            if (n == null) return new KDNode(v);
            int axis = depth % dims;
            if (v.emb()[axis] < n.item.emb()[axis]) n.left = insert(n.left, v, depth + 1);
            else n.right = insert(n.right, v, depth + 1);
            return n;
        }
        synchronized void insert(VectorItem v) { root = insert(root, v, 0); }

        void search(KDNode n, float[] q, int k, int depth, DistFn dist,
                    PriorityQueue<Hit> heap) {
            if (n == null) return;
            float dn = dist.apply(q, n.item.emb());
            if (heap.size() < k) heap.add(new Hit(dn, n.item.id()));
            else if (dn < heap.peek().distance()) { heap.poll(); heap.add(new Hit(dn, n.item.id())); }
            int axis = depth % dims;
            float diff = q[axis] - n.item.emb()[axis];
            KDNode closer = diff < 0 ? n.left : n.right;
            KDNode farther = diff < 0 ? n.right : n.left;
            search(closer, q, k, depth + 1, dist, heap);
            if (heap.size() < k || Math.abs(diff) < heap.peek().distance())
                search(farther, q, k, depth + 1, dist, heap);
        }

        synchronized List<Hit> knn(float[] q, int k, DistFn dist) {
            PriorityQueue<Hit> heap = new PriorityQueue<>(
                Comparator.comparingDouble(Hit::distance).reversed());
            search(root, q, k, 0, dist, heap);
            List<Hit> r = new ArrayList<>(heap);
            r.sort(Comparator.comparingDouble(Hit::distance).thenComparingInt(Hit::id));
            return r;
        }
        synchronized void rebuild(Collection<VectorItem> items) {
            root = null;
            for (VectorItem v : items) root = insert(root, v, 0);
        }
    }

    static class HNSW {
        static class Node {
            VectorItem item;
            int maxLayer;
            List<List<Integer>> neighbors = new ArrayList<>();
            Node(VectorItem item, int maxLayer) {
                this.item = item;
                this.maxLayer = maxLayer;
                for (int i = 0; i <= maxLayer; i++) neighbors.add(new ArrayList<>());
            }
        }
        final Map<Integer, Node> graph = new HashMap<>();
        final int M, M0, efBuild;
        final float mL;
        final Random rng = new Random(42);
        int topLayer = -1, entryPoint = -1;

        HNSW(int m, int efBuild) {
            M = m; M0 = 2 * m; this.efBuild = efBuild;
            mL = 1f / (float) Math.log(m);
        }
        int randomLevel() {
            return (int) Math.floor(-Math.log(Math.max(rng.nextDouble(), 1e-12)) * mL);
        }

        List<Hit> searchLayer(float[] q, int ep, int ef, int layer, DistFn dist) {
            Set<Integer> visited = new HashSet<>();
            PriorityQueue<Hit> candidates = new PriorityQueue<>(Comparator.comparingDouble(Hit::distance));
            PriorityQueue<Hit> found = new PriorityQueue<>(
                (a, b) -> Float.compare(b.distance(), a.distance()));
            float d = dist.apply(q, graph.get(ep).item.emb());
            visited.add(ep); candidates.add(new Hit(d, ep)); found.add(new Hit(d, ep));
            while (!candidates.isEmpty()) {
                Hit c = candidates.poll();
                if (found.size() >= ef && c.distance() > found.peek().distance()) break;
                Node node = graph.get(c.id());
                if (node == null || layer >= node.neighbors.size()) continue;
                for (int nid : node.neighbors.get(layer)) {
                    if (visited.contains(nid) || !graph.containsKey(nid)) continue;
                    visited.add(nid);
                    float nd = dist.apply(q, graph.get(nid).item.emb());
                    if (found.size() < ef || nd < found.peek().distance()) {
                        candidates.add(new Hit(nd, nid));
                        found.add(new Hit(nd, nid));
                        if (found.size() > ef) found.poll();
                    }
                }
            }
            List<Hit> result = new ArrayList<>(found);
            result.sort(Comparator.comparingDouble(Hit::distance).thenComparingInt(Hit::id));
            return result;
        }

        synchronized void insert(VectorItem item, DistFn dist) {
            int id = item.id(), level = randomLevel();
            graph.put(id, new Node(item, level));
            if (entryPoint == -1) { entryPoint = id; topLayer = level; return; }
            int ep = entryPoint;
            for (int lc = topLayer; lc > level; lc--) {
                Node node = graph.get(ep);
                if (lc < node.neighbors.size()) {
                    List<Hit> w = searchLayer(item.emb(), ep, 1, lc, dist);
                    if (!w.isEmpty()) ep = w.get(0).id();
                }
            }
            for (int lc = Math.min(topLayer, level); lc >= 0; lc--) {
                List<Hit> w = searchLayer(item.emb(), ep, efBuild, lc, dist);
                int maxM = lc == 0 ? M0 : M;
                List<Integer> selected = new ArrayList<>();
                for (int i = 0; i < Math.min(w.size(), maxM); i++) selected.add(w.get(i).id());
                graph.get(id).neighbors.get(lc).addAll(selected);
                for (int nid : selected) {
                    Node neighbor = graph.get(nid);
                    if (neighbor.neighbors.size() <= lc)
                        while (neighbor.neighbors.size() <= lc) neighbor.neighbors.add(new ArrayList<>());
                    List<Integer> connections = neighbor.neighbors.get(lc);
                    if (!connections.contains(id)) connections.add(id);
                    if (connections.size() > maxM) {
                        List<Hit> ds = new ArrayList<>();
                        for (int cid : connections)
                            if (graph.containsKey(cid))
                                ds.add(new Hit(dist.apply(neighbor.item.emb(), graph.get(cid).item.emb()), cid));
                        ds.sort(Comparator.comparingDouble(Hit::distance).thenComparingInt(Hit::id));
                        connections.clear();
                        for (int i = 0; i < Math.min(maxM, ds.size()); i++)
                            connections.add(ds.get(i).id());
                    }
                }
                if (!w.isEmpty()) ep = w.get(0).id();
            }
            if (level > topLayer) { topLayer = level; entryPoint = id; }
        }

        synchronized List<Hit> knn(float[] q, int k, int ef, DistFn dist) {
            if (entryPoint == -1) return List.of();
            int ep = entryPoint;
            for (int lc = topLayer; lc > 0; lc--) {
                Node node = graph.get(ep);
                if (lc < node.neighbors.size()) {
                    List<Hit> w = searchLayer(q, ep, 1, lc, dist);
                    if (!w.isEmpty()) ep = w.get(0).id();
                }
            }
            List<Hit> w = searchLayer(q, ep, Math.max(ef, k), 0, dist);
            return w.subList(0, Math.min(k, w.size()));
        }

        synchronized void remove(int id) {
            for (Node n : graph.values())
                for (List<Integer> layer : n.neighbors) layer.removeIf(v -> v == id);
            if (entryPoint == id) {
                entryPoint = graph.keySet().stream().filter(v -> v != id).findFirst().orElse(-1);
            }
            graph.remove(id);
        }

        synchronized String info() {
            int maxL = Math.max(topLayer + 1, 1);
            int[] nodesPerLayer = new int[maxL], edgesPerLayer = new int[maxL];
            StringJoiner nodes = new StringJoiner(","), edges = new StringJoiner(",");
            for (var e : graph.entrySet()) {
                int id = e.getKey(); Node nd = e.getValue();
                nodes.add("{\"id\":" + id + ",\"metadata\":" + json(nd.item.metadata()) +
                    ",\"category\":" + json(nd.item.category()) + ",\"maxLyr\":" + nd.maxLayer + "}");
                for (int lc = 0; lc <= nd.maxLayer && lc < maxL; lc++) {
                    nodesPerLayer[lc]++;
                    if (lc < nd.neighbors.size())
                        for (int nid : nd.neighbors.get(lc))
                            if (id < nid) {
                                edgesPerLayer[lc]++;
                                edges.add("{\"src\":" + id + ",\"dst\":" + nid + ",\"lyr\":" + lc + "}");
                            }
                }
            }
            return "{\"topLayer\":" + topLayer + ",\"nodeCount\":" + graph.size() +
                ",\"nodesPerLayer\":" + array(nodesPerLayer) +
                ",\"edgesPerLayer\":" + array(edgesPerLayer) +
                ",\"nodes\":[" + nodes + "],\"edges\":[" + edges + "]}";
        }
        synchronized int size() { return graph.size(); }
    }

    static class VectorDB {
        final Map<Integer, VectorItem> store = new LinkedHashMap<>();
        final BruteForce brute = new BruteForce();
        final KDTree kd;
        final HNSW hnsw = new HNSW(16, 200);
        final int dims;
        int nextId = 1;

        VectorDB(int dims) { this.dims = dims; kd = new KDTree(dims); }

        synchronized int insert(String meta, String cat, float[] emb, DistFn dist) {
            VectorItem v = new VectorItem(nextId++, meta, cat, emb);
            store.put(v.id(), v); brute.insert(v); kd.insert(v); hnsw.insert(v, dist);
            return v.id();
        }
        synchronized boolean remove(int id) {
            if (!store.containsKey(id)) return false;
            store.remove(id); brute.remove(id); hnsw.remove(id);
            kd.rebuild(store.values());
            return true;
        }
        synchronized String search(float[] q, int k, String metric, String algo) {
            DistFn dist = distance(metric);
            long start = System.nanoTime();
            List<Hit> raw;
            if ("bruteforce".equals(algo)) raw = brute.knn(q, k, dist);
            else if ("kdtree".equals(algo)) raw = kd.knn(q, k, dist);
            else raw = hnsw.knn(q, k, 50, dist);
            long us = (System.nanoTime() - start) / 1000;
            StringJoiner results = new StringJoiner(",");
            for (Hit hit : raw) {
                VectorItem v = store.get(hit.id());
                if (v != null)
                    results.add("{\"id\":" + v.id() + ",\"metadata\":" + json(v.metadata()) +
                        ",\"category\":" + json(v.category()) + ",\"distance\":" +
                        String.format(Locale.ROOT, "%.6f", hit.distance()) +
                        ",\"embedding\":" + vector(v.emb()) + "}");
            }
            return "{\"results\":[" + results + "],\"latencyUs\":" + us +
                ",\"algo\":" + json(algo) + ",\"metric\":" + json(metric) + "}";
        }
        synchronized String benchmark(float[] q, int k, String metric) {
            DistFn dist = distance(metric);
            long start = System.nanoTime(); brute.knn(q, k, dist);
            long bf = (System.nanoTime() - start) / 1000;
            start = System.nanoTime(); kd.knn(q, k, dist);
            long kdUs = (System.nanoTime() - start) / 1000;
            start = System.nanoTime(); hnsw.knn(q, k, 50, dist);
            long hUs = (System.nanoTime() - start) / 1000;
            return "{\"bruteforceUs\":" + bf + ",\"kdtreeUs\":" + kdUs +
                ",\"hnswUs\":" + hUs + ",\"itemCount\":" + store.size() + "}";
        }
        synchronized String itemsJson() {
            StringJoiner out = new StringJoiner(",");
            for (VectorItem v : store.values())
                out.add("{\"id\":" + v.id() + ",\"metadata\":" + json(v.metadata()) +
                    ",\"category\":" + json(v.category()) + ",\"embedding\":" + vector(v.emb()) + "}");
            return "[" + out + "]";
        }
        synchronized int size() { return store.size(); }
        synchronized String hnswInfo() { return hnsw.info(); }
    }

    record DocItem(int id, String title, String text, float[] emb) {}

    static class DocumentDB {
        final Map<Integer, DocItem> store = new LinkedHashMap<>();
        final HNSW hnsw = new HNSW(16, 200);
        final BruteForce brute = new BruteForce();
        int nextId = 1, dims;

        synchronized int insert(String title, String text, float[] emb) {
            if (dims == 0) dims = emb.length;
            DocItem d = new DocItem(nextId++, title, text, emb);
            store.put(d.id(), d);
            VectorItem v = new VectorItem(d.id(), title, "doc", emb);
            hnsw.insert(v, Main::cosine); brute.insert(v);
            return d.id();
        }
        synchronized List<Map.Entry<Float, DocItem>> search(float[] q, int k) {
            List<Hit> raw = store.size() < 10
                ? brute.knn(q, k, Main::cosine) : hnsw.knn(q, k, 50, Main::cosine);
            List<Map.Entry<Float, DocItem>> out = new ArrayList<>();
            for (Hit h : raw) {
                DocItem d = store.get(h.id());
                if (d != null && h.distance() <= 0.7f) out.add(new AbstractMap.SimpleEntry<>(h.distance(), d));
            }
            return out;
        }
        synchronized boolean remove(int id) {
            if (store.remove(id) == null) return false;
            hnsw.remove(id); brute.remove(id);
            return true;
        }
        synchronized Collection<DocItem> all() { return new ArrayList<>(store.values()); }
        synchronized int size() { return store.size(); }
        synchronized int getDims() { return dims; }
    }

    static class OllamaClient {
        final URI host = URI.create("http://127.0.0.1:11434");
        final String embedModel = "nomic-embed-text", genModel = "llama3.2";
        final HttpClient client = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(3)).build();

        boolean isAvailable() {
            try {
                HttpResponse<String> r = client.send(HttpRequest.newBuilder(host.resolve("/api/tags"))
                    .timeout(Duration.ofSeconds(3)).GET().build(), HttpResponse.BodyHandlers.ofString());
                return r.statusCode() == 200;
            } catch (Exception e) { return false; }
        }
        float[] embed(String text) {
            try {
                String body = "{\"model\":" + json(embedModel) + ",\"prompt\":" + json(text) + "}";
                HttpResponse<String> r = client.send(HttpRequest.newBuilder(host.resolve("/api/embeddings"))
                    .timeout(Duration.ofSeconds(30)).header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString());
                if (r.statusCode() != 200) return new float[0];
                return parseArray(extractArray(r.body(), "embedding"));
            } catch (Exception e) { return new float[0]; }
        }
        String generate(String prompt) {
            try {
                String body = "{\"model\":" + json(genModel) + ",\"prompt\":" + json(prompt) + ",\"stream\":false}";
                HttpResponse<String> r = client.send(HttpRequest.newBuilder(host.resolve("/api/generate"))
                    .timeout(Duration.ofSeconds(180)).header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString());
                if (r.statusCode() != 200) return "ERROR: Ollama unavailable. Run: ollama serve";
                return extractString(r.body(), "response");
            } catch (Exception e) { return "ERROR: Ollama unavailable. Run: ollama serve"; }
        }
    }

    static String json(String s) {
        if (s == null) return "null";
        StringBuilder o = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"' -> o.append("\\\"");
                case '\\' -> o.append("\\\\");
                case '\n' -> o.append("\\n");
                case '\r' -> o.append("\\r");
                case '\t' -> o.append("\\t");
                default -> o.append(c);
            }
        }
        return o.append('"').toString();
    }

    static String vector(float[] v) {
        StringJoiner out = new StringJoiner(",");
        for (float f : v) out.add(String.format(Locale.ROOT, "%.4f", f));
        return "[" + out + "]";
    }
    static String array(int[] v) {
        StringJoiner out = new StringJoiner(",");
        for (int n : v) out.add(Integer.toString(n));
        return "[" + out + "]";
    }
    static float[] parseVector(String s) {
        if (s == null || s.isBlank()) return new float[0];
        String[] parts = s.split(",");
        List<Float> out = new ArrayList<>();
        for (String p : parts) try { out.add(Float.parseFloat(p.trim())); } catch (Exception ignored) {}
        float[] r = new float[out.size()];
        for (int i = 0; i < r.length; i++) r[i] = out.get(i);
        return r;
    }
    static float[] parseArray(String s) { return parseVector(s); }

    static String extractString(String body, String key) {
        String needle = "\"" + key + "\"";
        int p = body.indexOf(needle);
        if (p < 0) return "";
        p = body.indexOf(':', p) + 1;
        while (p < body.length() && Character.isWhitespace(body.charAt(p))) p++;
        if (p >= body.length() || body.charAt(p) != '"') return "";
        p++;
        StringBuilder out = new StringBuilder();
        while (p < body.length()) {
            char c = body.charAt(p++);
            if (c == '"') break;
            if (c == '\\' && p < body.length()) {
                char e = body.charAt(p++);
                out.append(switch (e) { case 'n' -> '\n'; case 'r' -> '\r'; case 't' -> '\t'; default -> e; });
            } else out.append(c);
        }
        return out.toString();
    }
    static int extractInt(String body, String key, int def) {
        String needle = "\"" + key + "\"";
        int p = body.indexOf(needle);
        if (p < 0) return def;
        p = body.indexOf(':', p) + 1;
        try {
            StringBuilder n = new StringBuilder();
            while (p < body.length() && (Character.isDigit(body.charAt(p)) || body.charAt(p) == '-'))
                n.append(body.charAt(p++));
            return n.length() == 0 ? def : Integer.parseInt(n.toString());
        } catch (Exception e) { return def; }
    }
    static String extractArray(String body, String key) {
        int p = body.indexOf("\"" + key + "\"");
        if (p < 0) return "";
        p = body.indexOf('[', p);
        if (p < 0) return "";
        int depth = 1, e = p + 1;
        for (; e < body.length() && depth > 0; e++) {
            if (body.charAt(e) == '[') depth++;
            else if (body.charAt(e) == ']') depth--;
        }
        return body.substring(p + 1, e - 1);
    }
    static String extractObjectArrayValue(String body, String key) {
        return extractArray(body, key);
    }

    static List<String> chunkText(String text, int chunkWords, int overlapWords) {
        String[] words = text.trim().split("\\s+");
        if (words.length == 0) return List.of();
        if (words.length <= chunkWords) return List.of(text);
        List<String> chunks = new ArrayList<>();
        int step = chunkWords - overlapWords;
        for (int i = 0; i < words.length; i += step) {
            int end = Math.min(i + chunkWords, words.length);
            chunks.add(String.join(" ", Arrays.copyOfRange(words, i, end)));
            if (end == words.length) break;
        }
        return chunks;
    }

    static void loadDemo(VectorDB db) {
        Object[][] data = {
            {"Linked List: nodes connected by pointers","cs",new float[]{.90f,.85f,.72f,.68f,.12f,.08f,.15f,.10f,.05f,.08f,.06f,.09f,.07f,.11f,.08f,.06f}},
            {"Binary Search Tree: O(log n) search and insert","cs",new float[]{.88f,.82f,.78f,.74f,.15f,.10f,.08f,.12f,.06f,.07f,.08f,.05f,.09f,.06f,.07f,.10f}},
            {"Dynamic Programming: memoization overlapping subproblems","cs",new float[]{.82f,.76f,.88f,.80f,.20f,.18f,.12f,.09f,.07f,.06f,.08f,.07f,.08f,.09f,.06f,.07f}},
            {"Graph BFS and DFS: breadth and depth first traversal","cs",new float[]{.85f,.80f,.75f,.82f,.18f,.14f,.10f,.08f,.06f,.09f,.07f,.06f,.10f,.08f,.09f,.07f}},
            {"Hash Table: O(1) lookup with collision chaining","cs",new float[]{.87f,.78f,.70f,.76f,.13f,.11f,.09f,.14f,.08f,.07f,.06f,.08f,.07f,.10f,.08f,.09f}},
            {"Calculus: derivatives integrals and limits","math",new float[]{.12f,.15f,.18f,.10f,.91f,.86f,.78f,.72f,.08f,.06f,.07f,.09f,.07f,.08f,.06f,.10f}},
            {"Linear Algebra: matrices eigenvalues eigenvectors","math",new float[]{.20f,.18f,.15f,.12f,.88f,.90f,.82f,.76f,.09f,.07f,.08f,.06f,.10f,.07f,.08f,.09f}},
            {"Probability: distributions random variables Bayes theorem","math",new float[]{.15f,.12f,.20f,.18f,.84f,.80f,.88f,.82f,.07f,.08f,.06f,.10f,.09f,.06f,.09f,.08f}},
            {"Number Theory: primes modular arithmetic RSA cryptography","math",new float[]{.22f,.16f,.14f,.20f,.80f,.85f,.76f,.90f,.08f,.09f,.07f,.06f,.08f,.10f,.07f,.06f}},
            {"Combinatorics: permutations combinations generating functions","math",new float[]{.18f,.20f,.16f,.14f,.86f,.78f,.84f,.80f,.06f,.07f,.09f,.08f,.06f,.09f,.10f,.07f}},
            {"Neapolitan Pizza: wood-fired dough San Marzano tomatoes","food",new float[]{.08f,.06f,.09f,.07f,.07f,.08f,.06f,.09f,.90f,.86f,.78f,.72f,.08f,.06f,.09f,.07f}},
            {"Sushi: vinegared rice raw fish and nori rolls","food",new float[]{.06f,.08f,.07f,.09f,.09f,.06f,.08f,.07f,.86f,.90f,.82f,.76f,.07f,.09f,.06f,.08f}},
            {"Ramen: noodle soup with chashu pork and soft-boiled eggs","food",new float[]{.09f,.07f,.06f,.08f,.08f,.09f,.07f,.06f,.82f,.78f,.90f,.84f,.09f,.07f,.08f,.06f}},
            {"Tacos: corn tortillas with carnitas salsa and cilantro","food",new float[]{.07f,.09f,.08f,.06f,.06f,.07f,.09f,.08f,.78f,.82f,.86f,.90f,.06f,.08f,.07f,.09f}},
            {"Croissant: laminated pastry with buttery flaky layers","food",new float[]{.06f,.07f,.10f,.09f,.10f,.06f,.07f,.10f,.85f,.80f,.76f,.82f,.09f,.07f,.10f,.06f}},
            {"Basketball: fast-paced shooting dribbling slam dunks","sports",new float[]{.09f,.07f,.08f,.10f,.08f,.09f,.07f,.06f,.08f,.07f,.09f,.06f,.91f,.85f,.78f,.72f}},
            {"Football: tackles touchdowns field goals and strategy","sports",new float[]{.07f,.09f,.06f,.08f,.09f,.07f,.10f,.08f,.07f,.09f,.08f,.07f,.87f,.89f,.82f,.76f}},
            {"Tennis: racket volleys groundstrokes and Wimbledon serves","sports",new float[]{.08f,.06f,.09f,.07f,.07f,.08f,.06f,.09f,.09f,.06f,.07f,.08f,.83f,.80f,.88f,.82f}},
            {"Chess: openings endgames tactics strategic board game","sports",new float[]{.25f,.20f,.22f,.18f,.22f,.18f,.20f,.15f,.06f,.08f,.07f,.09f,.80f,.84f,.78f,.90f}},
            {"Swimming: butterfly freestyle backstroke Olympic competition","sports",new float[]{.06f,.08f,.07f,.09f,.08f,.06f,.09f,.07f,.10f,.08f,.06f,.07f,.85f,.82f,.86f,.80f}}
        };
        for (Object[] row : data)
            db.insert((String) row[0], (String) row[1], (float[]) row[2], Main::cosine);
    }

    static Map<String, String> queryParams(HttpExchange exchange) {
        Map<String, String> params = new HashMap<>();
        String raw = exchange.getRequestURI().getRawQuery();
        if (raw == null) return params;
        for (String pair : raw.split("&")) {
            int eq = pair.indexOf('=');
            if (eq >= 0) {
                try {
                    params.put(java.net.URLDecoder.decode(pair.substring(0, eq), StandardCharsets.UTF_8),
                        java.net.URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8));
                } catch (Exception ignored) {}
            }
        }
        return params;
    }

    static String requestBody(HttpExchange exchange) throws IOException {
        return new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
    }

    static void send(HttpExchange exchange, int status, String body, String type) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Access-Control-Allow-Origin", "*");
        exchange.getResponseHeaders().set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
        exchange.getResponseHeaders().set("Access-Control-Allow-Headers", "Content-Type");
        exchange.getResponseHeaders().set("Content-Type", type);
        exchange.sendResponseHeaders(status, bytes.length);
        try (var out = exchange.getResponseBody()) { out.write(bytes); }
    }

    public static void main(String[] args) throws Exception {
        VectorDB db = new VectorDB(DIMS);
        DocumentDB docDB = new DocumentDB();
        OllamaClient ollama = new OllamaClient();
        loadDemo(db);

        boolean ollamaUp = ollama.isAvailable();
        HttpServer server = HttpServer.create(new InetSocketAddress("0.0.0.0", 8080), 0);

        server.createContext("/", exchange -> {
            try {
                String path = exchange.getRequestURI().getPath();
                String method = exchange.getRequestMethod();

                if ("OPTIONS".equals(method)) {
                    send(exchange, 204, "", "text/plain");
                    return;
                }

                if ("/".equals(path) && "GET".equals(method)) {
                    Path file = Path.of("index.html");
                    if (!Files.exists(file)) {
                        send(exchange, 404, "Not found", "text/plain");
                    } else {
                        send(exchange, 200, Files.readString(file, StandardCharsets.UTF_8), "text/html");
                    }
                } else if ("/search".equals(path) && "GET".equals(method)) {
                    Map<String, String> p = queryParams(exchange);
                    float[] q = parseVector(p.getOrDefault("v", ""));
                    if (q.length != DIMS) {
                        send(exchange, 400, "{\"error\":\"need " + DIMS + "D vector\"}", "application/json");
                    } else {
                        int k = extractInt(p.getOrDefault("k", "5"), "x", 5);
                        if (k == 5 && p.containsKey("k")) try { k = Integer.parseInt(p.get("k")); } catch (Exception ignored) {}
                        String metric = p.getOrDefault("metric", "cosine");
                        String algo = p.getOrDefault("algo", "hnsw");
                        send(exchange, 200, db.search(q, k, metric, algo), "application/json");
                    }
                } else if ("/insert".equals(path) && "POST".equals(method)) {
                    String body = requestBody(exchange);
                    String meta = extractString(body, "metadata"), cat = extractString(body, "category");
                    float[] emb = parseArray(extractArray(body, "embedding"));
                    if (meta.isEmpty() || emb.length != DIMS)
                        send(exchange, 400, "{\"error\":\"invalid body\"}", "application/json");
                    else {
                        int id = db.insert(meta, cat.isEmpty() ? "cs" : cat, emb, Main::cosine);
                        send(exchange, 200, "{\"id\":" + id + "}", "application/json");
                    }
                } else if (path.startsWith("/delete/") && "DELETE".equals(method)) {
                    int id = Integer.parseInt(path.substring("/delete/".length()));
                    boolean ok = db.remove(id);
                    send(exchange, 200, "{\"ok\":" + ok + "}", "application/json");
                } else if ("/items".equals(path) && "GET".equals(method)) {
                    send(exchange, 200, db.itemsJson(), "application/json");
                } else if ("/benchmark".equals(path) && "GET".equals(method)) {
                    Map<String, String> p = queryParams(exchange);
                    float[] q = parseVector(p.getOrDefault("v", ""));
                    if (q.length != DIMS)
                        send(exchange, 400, "{\"error\":\"need " + DIMS + "D vector\"}", "application/json");
                    else {
                        int k = 5;
                        try { k = Integer.parseInt(p.getOrDefault("k", "5")); } catch (Exception ignored) {}
                        send(exchange, 200, db.benchmark(q, k, p.getOrDefault("metric", "cosine")), "application/json");
                    }
                } else if ("/hnsw-info".equals(path) && "GET".equals(method)) {
                    send(exchange, 200, db.hnswInfo(), "application/json");
                } else if ("/stats".equals(path) && "GET".equals(method)) {
                    send(exchange, 200, "{\"count\":" + db.size() + ",\"dims\":" + DIMS +
                        ",\"algorithms\":[\"bruteforce\",\"kdtree\",\"hnsw\"]," +
                        "\"metrics\":[\"euclidean\",\"cosine\",\"manhattan\"]}", "application/json");
                } else if ("/status".equals(path) && "GET".equals(method)) {
                    boolean up = ollama.isAvailable();
                    send(exchange, 200, "{\"ollamaAvailable\":" + up +
                        ",\"embedModel\":" + json(ollama.embedModel) + ",\"genModel\":" + json(ollama.genModel) +
                        ",\"docCount\":" + docDB.size() + ",\"docDims\":" + docDB.getDims() +
                        ",\"demoDims\":" + DIMS + ",\"demoCount\":" + db.size() + "}", "application/json");
                } else if ("/doc/insert".equals(path) && "POST".equals(method)) {
                    String body = requestBody(exchange);
                    String title = extractString(body, "title"), text = extractString(body, "text");
                    if (title.isEmpty() || text.isEmpty()) {
                        send(exchange, 400, "{\"error\":\"need title and text\"}", "application/json");
                    } else {
                        List<String> chunks = chunkText(text, 250, 30);
                        List<Integer> ids = new ArrayList<>();
                        boolean failed = false;
                        for (int i = 0; i < chunks.size(); i++) {
                            float[] emb = ollama.embed(chunks.get(i));
                            if (emb.length == 0) { failed = true; break; }
                            String chunkTitle = chunks.size() > 1
                                ? title + " [" + (i + 1) + "/" + chunks.size() + "]" : title;
                            ids.add(docDB.insert(chunkTitle, chunks.get(i), emb));
                        }
                        if (failed)
                            send(exchange, 503, "{\"error\":\"Ollama unavailable. Install from https://ollama.com then run: ollama pull nomic-embed-text && ollama pull llama3.2\"}", "application/json");
                        else {
                            StringJoiner idJson = new StringJoiner(",");
                            for (int id : ids) idJson.add(Integer.toString(id));
                            send(exchange, 200, "{\"ids\":[" + idJson + "],\"chunks\":" + chunks.size() +
                                ",\"dims\":" + docDB.getDims() + "}", "application/json");
                        }
                    }
                } else if ("/doc/list".equals(path) && "GET".equals(method)) {
                    StringJoiner docs = new StringJoiner(",");
                    for (DocItem d : docDB.all()) {
                        String preview = d.text().length() > 120
                            ? d.text().substring(0, 120) + "…" : d.text();
                        int words = d.text().trim().isEmpty() ? 0 : d.text().trim().split("\\s+").length;
                        docs.add("{\"id\":" + d.id() + ",\"title\":" + json(d.title()) +
                            ",\"preview\":" + json(preview) + ",\"words\":" + words + "}");
                    }
                    send(exchange, 200, "[" + docs + "]", "application/json");
                } else if (path.startsWith("/doc/delete/") && "DELETE".equals(method)) {
                    int id = Integer.parseInt(path.substring("/doc/delete/".length()));
                    boolean ok = docDB.remove(id);
                    send(exchange, 200, "{\"ok\":" + ok + "}", "application/json");
                } else if (("/doc/search".equals(path) || "/doc/ask".equals(path)) && "POST".equals(method)) {
                    String body = requestBody(exchange);
                    String question = extractString(body, "question");
                    int k = extractInt(body, "k", 3);
                    if (question.isEmpty())
                        send(exchange, 400, "{\"error\":\"need question\"}", "application/json");
                    else {
                        float[] qEmb = ollama.embed(question);
                        if (qEmb.length == 0)
                            send(exchange, 503, "{\"error\":\"Ollama unavailable\"}", "application/json");
                        else {
                            var hits = docDB.search(qEmb, k);
                            if ("/doc/search".equals(path)) {
                                StringJoiner contexts = new StringJoiner(",");
                                for (var hit : hits)
                                    contexts.add("{\"id\":" + hit.getValue().id() +
                                        ",\"title\":" + json(hit.getValue().title()) +
                                        ",\"distance\":" + String.format(Locale.ROOT, "%.4f", hit.getKey()) + "}");
                                send(exchange, 200, "{\"contexts\":[" + contexts + "]}", "application/json");
                            } else {
                                StringBuilder ctx = new StringBuilder();
                                for (int i = 0; i < hits.size(); i++) {
                                    DocItem d = hits.get(i).getValue();
                                    ctx.append("[").append(i + 1).append("] ").append(d.title()).append(":\n")
                                        .append(d.text()).append("\n\n");
                                }
                                String prompt = "You are a helpful assistant. Answer the user's question directly. " +
                                    "Use the provided context if it contains relevant information. " +
                                    "If it doesn't, just use your own general knowledge. " +
                                    "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. " +
                                    "Just answer the question naturally.\n\nContext:\n" + ctx +
                                    "Question: " + question + "\n\nAnswer:";
                                String answer = ollama.generate(prompt);
                                StringJoiner contexts = new StringJoiner(",");
                                for (var hit : hits)
                                    contexts.add("{\"id\":" + hit.getValue().id() +
                                        ",\"title\":" + json(hit.getValue().title()) +
                                        ",\"text\":" + json(hit.getValue().text()) +
                                        ",\"distance\":" + String.format(Locale.ROOT, "%.4f", hit.getKey()) + "}");
                                send(exchange, 200, "{\"answer\":" + json(answer) +
                                    ",\"model\":" + json(ollama.genModel) + ",\"contexts\":[" + contexts +
                                    "],\"docCount\":" + docDB.size() + "}", "application/json");
                            }
                        }
                    }
                } else {
                    send(exchange, 404, "{\"error\":\"not found\"}", "application/json");
                }
            } catch (Exception e) {
                send(exchange, 500, "{\"error\":" + json(e.getMessage()) + "}", "application/json");
            }
        });

        server.setExecutor(java.util.concurrent.Executors.newCachedThreadPool());
        server.start();
        System.out.println("=== VectorDB Engine ===");
        System.out.println("http://localhost:8080");
        System.out.println(db.size() + " demo vectors | " + DIMS + " dims | HNSW+KD-Tree+BruteForce");
        System.out.println("Ollama: " + (ollamaUp ? "ONLINE" : "OFFLINE (install from ollama.com)"));
        if (ollamaUp) System.out.println("  embed model: " + ollama.embedModel + "  gen model: " + ollama.genModel);
    }
}
