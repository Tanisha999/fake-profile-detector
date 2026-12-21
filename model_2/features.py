"""Turn a profile into model features. Shared by training and the server."""

# Same names and order as the dataset columns.
FEATURES = [
    "profile pic",
    "nums/length username",
    "fullname words",
    "nums/length fullname",
    "name==username",
    "description length",
    "external URL",
    "private",
    "#posts",
    "#followers",
    "#follows",
]
TARGET = "fake"


def digit_ratio(text):
    """Share of characters that are digits, to 2 decimals as in the dataset."""
    if not text:
        return 0.0
    return round(sum(c.isdigit() for c in text) / len(text), 2)


def profile_to_features(profile):
    """Convert a validated profile dict to a {feature: number} dict."""
    username = profile["username"]
    full_name = profile["full_name"]
    return {
        "profile pic": int(profile["has_profile_pic"]),
        "nums/length username": digit_ratio(username),
        "fullname words": len(full_name.split()),
        "nums/length fullname": digit_ratio(full_name),
        "name==username": int(full_name == username),
        "description length": len(profile["bio"]),
        "external URL": int(profile["has_external_url"]),
        "private": int(profile["is_private"]),
        "#posts": profile["posts"],
        "#followers": profile["followers"],
        "#follows": profile["follows"],
    }
