import com.github.jelmerk.hnswlib.core.Item;

import java.io.Serial;
import java.util.Arrays;

public class Word implements Item<String, double[]> {

    @Serial
    private static final long serialVersionUID = 1L;

    private final String id;
    private final double[] vector;

    public Word(String id, double[] vector) {
        this.id = id;
        this.vector = vector;
    }

    @Override
    public String id() {
        return id;
    }

    @Override
    public double[] vector() {
        return vector;
    }

    @Override
    public int dimensions() {
        return vector.length;
    }

    @Override
    public String toString() {
        return id;
    }
}