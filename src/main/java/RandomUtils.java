import java.util.ArrayList;
import java.util.List;

public class RandomUtils {
    public static double[] random(int dim) {
        double[] vec = new double[dim];
        for (int i = 0; i < dim; i++) {
            vec[i] = Math.random() * 2f - 1f;
        }
        return vec;
    }

    public static <T> T random(List<T> list) {
        return list.get((int) (Math.random() * list.size()));
    }

    public static String string(int a, int b) {
        int len = (int) (Math.random() * (b - a) + a);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < len; i++) {
            sb.append('a' + (char) (Math.random() * 26));
        }
        return sb.toString();
    }

    public static String string() {
        return string(4, 10);
    }

    public static Word vector(int dim) {
        return new Word(string(), random(dim));
    }

    public static List<Word> vectors(int n, int dim) {
        List<Word> vecs = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            vecs.add(vector(dim));
        }
        return vecs;
    }


}
