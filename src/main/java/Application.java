import com.github.jelmerk.hnswlib.core.DistanceFunctions;
import com.github.jelmerk.hnswlib.core.Index;
import com.github.jelmerk.hnswlib.core.SearchResult;
import com.github.jelmerk.hnswlib.core.hnsw.HnswIndex;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

import static java.util.concurrent.TimeUnit.MILLISECONDS;

public class Application {
    static int limit = 100_000;
    static boolean fromDisk = true;

    private static HnswIndex<String, double[], Word, Double> hnswSimple(List<Word> words) throws IOException, InterruptedException {
        int dim = words.getFirst().dimensions();
        HnswIndex<String, double[], Word, Double> hnswIndex;
        hnswIndex = HnswIndex.newBuilder(dim, DistanceFunctions.DOUBLE_EUCLIDEAN_DISTANCE, words.size()).withM(16).withEf(200).withEfConstruction(200).build();
        hnswIndex.addAll(words);
        return hnswIndex;
    }

    private static ClusteredHNSWIndex clusteredSimple(List<Word> words, int clusters) throws IOException, InterruptedException {
        int dim = words.getFirst().dimensions();
        ClusteredHNSWIndex hnswIndex;
        hnswIndex = new ClusteredHNSWIndex(words, clusters, dim);
        hnswIndex.addAll(words);
        return hnswIndex;
    }


    private static HnswIndex<String, double[], Word, Double> hnsw(List<Word> words) throws IOException, InterruptedException {
        int dim = words.getFirst().dimensions();
        HnswIndex<String, double[], Word, Double> hnswIndex;
        String file = "hnsw/basic" + limit / 1000 + "k.hnsw";
        if (!Files.exists(Path.of(file))) {
            System.out.printf("Creating index %s\n", file);

            System.out.println("Constructing index.");
            hnswIndex = HnswIndex.newBuilder(dim, DistanceFunctions.DOUBLE_EUCLIDEAN_DISTANCE, words.size()).withM(16).withEf(200).withEfConstruction(200).build();
            long start = System.currentTimeMillis();
            hnswIndex.addAll(words, (workDone, max) -> System.out.printf("Added %d out of %d words to the index.\n", workDone, max));
            long end = System.currentTimeMillis();

            long duration = end - start;

            System.out.printf("Creating index with %d words took %d millis which is %d minutes.%n", hnswIndex.size(), duration, MILLISECONDS.toMinutes(duration));

            hnswIndex.save(new File(file));
        } else {
            long start = System.currentTimeMillis();
            hnswIndex = HnswIndex.load(new File(file));
            long end = System.currentTimeMillis();

            long duration = end - start;
            System.out.printf("Creating index with %d words took %d millis which is %d minutes.%n", hnswIndex.size(), duration, MILLISECONDS.toMinutes(duration));

        }
        return hnswIndex;
    }

    private static ClusteredHNSWIndex clustered(List<Word> words, int clusters) throws IOException, InterruptedException {
        int dim = words.getFirst().dimensions();
        ClusteredHNSWIndex hnswIndex;
        String file = "cluster/basic" + limit / 1000 + "k.cluster";
        if (!Files.exists(Path.of(file))) {
            System.out.printf("Creating index %s\n", file);

            System.out.println("Constructing index.");
            hnswIndex = new ClusteredHNSWIndex(words, clusters, dim);
            long start = System.currentTimeMillis();
            hnswIndex.addAll(words, (workDone, max) -> System.out.printf("Added %d out of %d words to the index.\n", workDone, max));
            long end = System.currentTimeMillis();

            long duration = end - start;

            System.out.printf("Creating index with %d words took %d millis which is %d minutes.%n", hnswIndex.size(), duration, MILLISECONDS.toMinutes(duration));

            hnswIndex.save(new File(file));
        } else {
            long start = System.currentTimeMillis();
            hnswIndex = ClusteredHNSWIndex.load(new File(file));
            long end = System.currentTimeMillis();

            long duration = end - start;
            System.out.printf("Creating index with %d words took %d millis which is %d minutes.%n", hnswIndex.size(), duration, MILLISECONDS.toMinutes(duration));

        }
        return hnswIndex;
    }

    public static Result benchmark(Index<String, double[], Word, Double> hnswIndex, List<Word> words, int n) {
//            System.out.println(hnswIndex.findNeighbors("\"", 5));
        long t = System.currentTimeMillis();
        double quality = 0;
        for (int i = 0; i < n; i++) {
            var res = hnswIndex.findNearest(RandomUtils.random(words).vector(), 4);
            quality += res.stream().map(SearchResult::distance).reduce(0.0, Double::sum);
        }
        long t2 = System.currentTimeMillis();
        return new Result(t2 - t, quality / n);

    }

    public static void compareDim() throws IOException, InterruptedException {
        List<List<Result>> out = new ArrayList<>();
        int a = 2, b = 100, step = 10;
        int tests = 200;
        for (int i = a; i <= b; i += step) {
            List<Word> words = RandomUtils.vectors(100000, i);
            var clusteredHNSWIndex = clusteredSimple(words, 200);
            var clusteredResult = benchmark(clusteredHNSWIndex, words, tests);
//            long clusteredResult=0;
            var hnswIndex = hnswSimple(words);
            var hnswResult = benchmark(hnswIndex, words, tests);

//            System.out.printf("Completed %d/%d -> (%s)\n", i, b, List.of(hnswResult, clusteredResult));
            System.out.printf("Completed %d/%d -> (%s)\n", i, b, hnswResult.compare(clusteredResult));

            out.add(List.of(hnswResult, clusteredResult));
        }
        System.out.println(out);
    }

    public static void main(String[] args) throws IOException, InterruptedException {
        List<Word> words = loadWordVectors(Path.of("res/glove.6B.100d.txt"));

        Index<String, double[], Word, Double> hnsw = hnsw(words);
        Index<String, double[], Word, Double> hnswClustered = clustered(words, 200);
        var hnswResult=benchmark(hnsw, words, 10000);
        var clusteredResult=benchmark(hnswClustered, words, 10000);
        System.out.println(hnswResult.compare(clusteredResult));
//        long t = System.currentTimeMillis();
//        int n = 200;
//        double quality = 0;
//        for (int i = 0; i < n; i++) {
//            var res = hnswClustered.findNearest(RandomUtils.random(words).vector(), 4);
//            quality += res.stream().map(SearchResult::distance).reduce(0.0, Double::sum);
//        }
//        long t2 = System.currentTimeMillis();
//        long duration = t2 - t;
//        System.out.printf("Searching for %d words took %d millis which is %d minutes.%n", n, duration, MILLISECONDS.toMinutes(duration));
//        System.out.printf("The quality was %f\n", quality / n);


    }

    private static List<Word> loadWordVectors(Path path) throws IOException {
        System.out.printf("Loading words from %s%n", path);

        try (BufferedReader reader = new BufferedReader(new InputStreamReader(Files.newInputStream(path), StandardCharsets.UTF_8))) {
            return reader.lines().skip(1).map(line -> {
                String[] tokens = line.split(" ");

                String word = tokens[0];

                double[] vector = new double[tokens.length - 1];
                for (int i = 1; i < tokens.length - 1; i++) {
                    vector[i] = Double.parseDouble(tokens[i]);
                }

                return new Word(word, vector); // normalize the vector so we can do inner product search
            }).limit(limit).collect(Collectors.toList());
        }
    }

}
