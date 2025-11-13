public class Result {
    long time;
    double quality;

    public Result(long time, double quality) {
        this.time = time;
        this.quality = quality;
    }

    @Override
    public String toString() {
        return time + "/" + Math.round(quality * 1000);
    }

    public String compare(Result r) {
        return String.format("%.2f %.2f", time / (double) r.time, quality / r.quality);
    }
}
