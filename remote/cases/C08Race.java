import java.util.HashMap;
import java.util.Map;

public class C08Race {
    private final Map<String, Integer> hits = new HashMap<>();

    // called concurrently from many request threads
    public void record(String page) {
        Integer current = hits.get(page);
        hits.put(page, current == null ? 1 : current + 1);
    }

    public int get(String page) {
        return hits.getOrDefault(page, 0);
    }
}
