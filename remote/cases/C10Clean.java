import java.util.Objects;
import java.util.Optional;

public final class C10Clean {
    private final Repository repository;

    public C10Clean(Repository repository) {
        this.repository = Objects.requireNonNull(repository);
    }

    public Optional<String> emailOf(long id) {
        if (id <= 0) {
            return Optional.empty();
        }
        return repository.findEmail(id).map(String::trim);
    }

    public interface Repository {
        Optional<String> findEmail(long id);
    }
}
