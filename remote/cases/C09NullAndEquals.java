public class C09NullAndEquals {
    public static boolean isAdmin(User user) {
        return user.getRole() == "ADMIN";
    }

    public static String displayName(User user) {
        if (user == null) {
            return "anonymous";
        }
        return user.getFirstName().trim() + " " + user.getLastName();
    }

    public interface User {
        String getRole();
        String getFirstName();  // may return null
        String getLastName();
    }
}
