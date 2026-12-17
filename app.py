import os
import tempfile

import streamlit as st

from shopping_agent import build_agent, extract_text, get_recent_orders

# ---------------------------------------------------------------------------
# Page config & Secrets bridge (must run before initializing the agent)
# ---------------------------------------------------------------------------
st.set_page_config(page_title="ShopAgent AI — Shopping Assistant", page_icon="🛒", layout="wide")

for secret_key in ("GROQ_API_KEY", "GROQ_TEXT_MODEL", "GROQ_VISION_MODEL", "SERPER_API_KEY"):
    try:
        if secret_key in st.secrets and not os.getenv(secret_key):
            os.environ[secret_key] = str(st.secrets[secret_key])
    except Exception:
        pass


@st.cache_resource
def load_agent():
    return build_agent()


# ---------------------------------------------------------------------------
# Initialize session state early
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_image_path" not in st.session_state:
    st.session_state.pending_image_path = None
if "pending_image_cleanup" not in st.session_state:
    st.session_state.pending_image_cleanup = False


def run_agent_turn() -> str:
    """Invoke the agent with clean role/content pairs and handle API errors gracefully."""
    api_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    last_err = None
    for attempt in range(2):
        try:
            result = agent.invoke({"messages": api_messages})
            return extract_text(result["messages"][-1].content).replace("`", "")
        except Exception as e:
            last_err = str(e)
            if "tool_use_failed" in last_err and attempt == 0:
                continue
            if "429" in last_err or "rate_limit" in last_err.lower():
                return "I hit Groq's rate limit for a moment. Please wait a few seconds and try again."
            return f"Something went wrong while contacting the AI service: {last_err}"
    return f"Something went wrong while contacting the AI service: {last_err}"

# ---------------------------------------------------------------------------
# Header & Agent Check
# ---------------------------------------------------------------------------
st.title("🛒 ShopAgent AI")
st.caption("Tell me what you want — I'll search, compare ratings, analyze product photos, and place your order.")

try:
    agent = load_agent()
except ValueError as err:
    st.error(str(err))
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar — Shop by Image, Sample Photos & Recent Orders
# ---------------------------------------------------------------------------
RESOURCES_DIR = os.path.join(os.path.dirname(__file__), "resources")

with st.sidebar:
    st.header("Shop by Image")
    st.caption("Upload a product photo and I'll find matching items in our catalog.")

    uploaded_file = st.file_uploader(
        "Upload product image", type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file:
        st.image(uploaded_file, width="stretch")

    if uploaded_file and st.button("Find similar products", width="stretch", type="primary"):
        suffix = os.path.splitext(uploaded_file.name)[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            image_path = tmp.name

        prompt = (
            "I uploaded a product image. Please analyze it and find similar products "
            f"in the store. Image path: {image_path}"
        )
        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt,
                "display": f"Searching by image: **{uploaded_file.name}**",
            }
        )
        st.session_state.pending_image_path = image_path
        st.session_state.pending_image_cleanup = True
        st.rerun()

    # One-click sample images from resources/ so portfolio visitors can test vision immediately
    sample_images = [
        ("Try Honey Photo", os.path.join(RESOURCES_DIR, "honey.png"), "honey.png"),
        ("Try Oats Photo", os.path.join(RESOURCES_DIR, "oats.png"), "oats.png"),
    ]
    available_samples = [s for s in sample_images if os.path.exists(s[1])]
    if available_samples:
        st.divider()
        st.subheader("Quick Demo Images")
        cols = st.columns(len(available_samples))
        for col, (label, path, fname) in zip(cols, available_samples):
            with col:
                if st.button(label, width="stretch"):
                    prompt = (
                        "I uploaded a product image. Please analyze it and find similar products "
                        f"in the store. Image path: {path}"
                    )
                    st.session_state.messages.append(
                        {
                            "role": "user",
                            "content": prompt,
                            "display": f"Searching by sample image: **{fname}**",
                        }
                    )
                    st.session_state.pending_image_path = path
                    st.session_state.pending_image_cleanup = False
                    st.rerun()

    st.divider()
    with st.expander("Recent Demo Orders", expanded=False):
        orders = get_recent_orders(5)
        if not orders:
            st.caption("No orders placed yet.")
        else:
            for o in orders:
                st.markdown(f"**#{o['id']}** — {o['product_name']} (`${o['price']:.2f}`)")

    if st.button("Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.session_state.pending_image_path = None
        st.session_state.pending_image_cleanup = False
        st.rerun()

# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        shown = msg.get("display", msg["content"])
        st.markdown(shown.replace("$", r"\$"))

# ---------------------------------------------------------------------------
# Process pending image search
# ---------------------------------------------------------------------------
if st.session_state.pending_image_path:
    image_path = st.session_state.pending_image_path
    should_cleanup = st.session_state.pending_image_cleanup

    with st.chat_message("assistant"):
        with st.spinner("Analyzing image and searching catalog…"):
            try:
                response = run_agent_turn()
            finally:
                if should_cleanup and os.path.exists(image_path):
                    try:
                        os.remove(image_path)
                    except OSError:
                        pass
        st.markdown(response.replace("$", r"\$"))

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.session_state.pending_image_path = None
    st.session_state.pending_image_cleanup = False
    st.rerun()

# ---------------------------------------------------------------------------
# Text chat input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("e.g. I want organic honey under $15 with 4.5+ rating"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt.replace("$", r"\$"))

    with st.chat_message("assistant"):
        with st.spinner("Searching products and checking ratings…"):
            response = run_agent_turn()
        st.markdown(response.replace("$", r"\$"))

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()
