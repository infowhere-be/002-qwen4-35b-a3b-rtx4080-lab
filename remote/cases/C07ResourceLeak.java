import java.io.*;
import java.util.*;

public class C07ResourceLeak {
    public static List<String> readLines(String path) throws IOException {
        BufferedReader reader = new BufferedReader(new FileReader(path));
        List<String> lines = new ArrayList<>();
        String line;
        while ((line = reader.readLine()) != null) {
            lines.add(line.trim());
        }
        return lines;
    }
}
