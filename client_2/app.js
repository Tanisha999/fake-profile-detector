const form = document.getElementById("profileForm");
const button = document.getElementById("predictButton");
const result = document.getElementById("result");

function add(parent, tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    parent.append(element);
    return element;
}

function show(className) {
    result.replaceChildren();
    result.className = className;
    result.hidden = false;
}

function showError(data) {
    show("error");
    add(result, "p", data.error || "Something went wrong.");
    const list = add(result, "ul");
    for (const [field, message] of Object.entries(data.fields || {})) {
        add(list, "li", `${field.replaceAll("_", " ")}: ${message}`);
    }
}

function showPrediction(data) {
    show(data.prediction);
    add(result, "h2", data.prediction === "fake" ? "Likely fake" : "Likely genuine");
    add(result, "p", `Fake score: ${Math.round(data.fake_score * 100)} out of 100`);
    const meter = add(result, "div", "", "meter");
    add(meter, "div").style.width = `${data.fake_score * 100}%`;

    if (data.reasons.length) {
        add(result, "h3", "What influenced this most");
        const list = add(result, "ul");
        for (const reason of data.reasons) {
            add(list, "li", `${reason.text} (points to ${reason.points_to})`);
        }
    }
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const fields = form.elements;
    const profile = {
        username: fields.username.value,
        full_name: fields.full_name.value,
        bio: fields.bio.value,
        posts: Number(fields.posts.value),
        followers: Number(fields.followers.value),
        follows: Number(fields.follows.value),
        has_profile_pic: fields.has_profile_pic.checked,
        has_external_url: fields.has_external_url.checked,
        is_private: fields.is_private.checked,
    };

    button.disabled = true;
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(profile),
        });
        const data = await response.json();
        if (response.ok) showPrediction(data);
        else showError(data);
    } catch (error) {
        console.error(error);
        showError({ error: "Could not reach the server. Is it running?" });
    } finally {
        button.disabled = false;
    }
});
