import com.github.jelmerk.hnswlib.core.DistanceFunctions;
import com.github.jelmerk.hnswlib.core.Index;
import com.github.jelmerk.hnswlib.core.Item;
import com.github.jelmerk.hnswlib.core.SearchResult;
import com.github.jelmerk.hnswlib.core.hnsw.HnswIndex;
import com.github.jelmerk.hnswlib.core.util.ClassLoaderObjectInputStream;
import smile.classification.KNN;
import smile.clustering.CentroidClustering;
import smile.clustering.Clustering;
import smile.clustering.DBSCAN;
import smile.clustering.KMeans;
import smile.neighbor.KDTree;
import smile.neighbor.KNNSearch;
import smile.neighbor.LSH;
import smile.neighbor.Neighbor;

import java.io.*;
import java.util.Arrays;
import java.util.Collection;
import java.util.List;
import java.util.Optional;
import java.util.stream.IntStream;

public class ClusteredHNSWIndex
        implements Index<String, double[], Word, Double> {
    int nClusters = 3;
    HnswIndex<String, double[], Word, Double>[] hnsw;

    KNNSearch<double[], HnswIndex<String, double[], Word, Double>> tree;

    public ClusteredHNSWIndex() {
    }


    public ClusteredHNSWIndex(List<Word> words, int n, int dim) {
        double[][] vec = new double[n][];
        hnsw = new HnswIndex[n];
        for (int i = 0; i < n; i++) {
            vec[i] = RandomUtils.random(words).vector();
            hnsw[i] = HnswIndex.newBuilder(dim, DistanceFunctions.DOUBLE_EUCLIDEAN_DISTANCE, words.size()).withM(16).withEf(200).withEfConstruction(200).build();

        }
        tree = new KDTree<>(vec, hnsw);
//        tree = new LSH<>(vec, hnsw, 10000);

    }

    int count = 0;

    private static boolean check(double v1, double first, double epsilon) {
        return v1 / first < epsilon;
    }

    @Override
    public boolean add(Word item) {
//        if (count % 10000 == 0) System.out.println(count);
        count++;
        int isInserted = 0;

        boolean dilate = true;
        if (!dilate) {
            //ADD 3
            for (int i = 0; i < 3; i++) {
                boolean v1 = tree.search(item.vector(), nClusters)[i].value().add(item);
                if (v1) isInserted++;
            }
        } else {
            //DILATE 3
            int nDial = 3;
            double epsilon = 1.4;
            List<Neighbor<double[], HnswIndex<String, double[], Word, Double>>> n =
                    IntStream.range(0, nDial)
                            .mapToObj(i -> tree.search(item.vector(), nClusters)[i])
                            .toList();
            for (var x : n) {
                if (check(x.distance(), n.getFirst().distance(), epsilon)) {
                    boolean v1 = x.value().add(item);
                    if (v1) isInserted++;
                } else {
                    break;
                }
            }
        }
//        boolean v2 = tree.search(item.vector(), nClusters)[1].value().add(item);
        return isInserted > 0;
    }

    @Override
    public boolean remove(String tId, long version) {
        throw new UnsupportedOperationException();

    }

    @Override
    public int size() {
        return Arrays.stream(hnsw).map(HnswIndex::size).reduce(0, Integer::sum);
    }

    @Override
    public Optional<Word> get(String tId) {
        return Arrays.stream(hnsw).map(x -> x.get(tId)).flatMap(Optional::stream).findFirst();
    }

    @Override
    public Collection<Word> items() {
        Collection<Word> words = hnsw[0].items();
        for (int i = 1; i < hnsw.length; i++) {
            words.addAll(hnsw[i].items());
        }
        return words;
    }

    @Override
    public List<SearchResult<Word, Double>> findNearest(double[] tVector, int k) {
        return Arrays.stream(tree.search(tVector, nClusters)).parallel()
                .map(Neighbor::value)
                .map(x -> x.findNearest(tVector, k))
                .flatMap(List::stream)
                .sorted().distinct()
                .limit(k)
                .toList()
                ;

//        return Arrays.stream(hnsw)
//                .limit(nClusters)
//                .map(x -> x.findNearest(tVector, k))
//                .flatMap(List::stream)
//                .sorted()
//                .limit(k)
//                .toList()
//                ;
    }

    @Override
    public void save(OutputStream out) throws IOException {
        try (ObjectOutputStream oos = new ObjectOutputStream(out)) {
            oos.writeObject(this);
        }

    }


    public static ClusteredHNSWIndex load(File file)
            throws IOException {
        return load(new FileInputStream(file));
    }

    public static ClusteredHNSWIndex load(InputStream inputStream)
            throws IOException {
        return load(inputStream, Thread.currentThread().getContextClassLoader());
    }

    public static ClusteredHNSWIndex load(InputStream inputStream, ClassLoader classLoader)
            throws IOException {

        try (ObjectInputStream ois = new ClassLoaderObjectInputStream(classLoader, inputStream)) {
            return (ClusteredHNSWIndex) ois.readObject();
        } catch (ClassNotFoundException e) {
            throw new IllegalArgumentException("Could not read input file.", e);
        }
    }

}
