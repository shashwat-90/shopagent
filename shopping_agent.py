import base64
import json
import os
import re
import sqlite3
from typing import Any, Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from reviews_api import get_product_rating, get_ratings_for_products
from setup_db import ensure_database

load_dotenv()

DB_PATH = os.path.join(os.path.dirname(__file__), "store.db")
DEFAULT_TEXT_MODEL = "openai/gpt-oss-120b"
DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"


def extract_text(content: Any) -> str:
    """Safely convert LangChain message content (str or content blocks) to plain text."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        text = "\n".join(p for p in parts if p)
    else:
        text = str(content)

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text


def _get_api_key() -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file locally or Streamlit Secrets in deployment."
        )
    return api_key


def _get_vision_llm() -> ChatGroq:
    model_name = os.getenv("GROQ_VISION_MODEL", DEFAULT_VISION_MODEL)
    kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.2,
        "max_retries": 2,
        "api_key": _get_api_key(),
    }
    if "qwen" in model_name.lower():
        kwargs["reasoning_format"] = "hidden"
    return ChatGroq(**kwargs)


def get_recent_orders(limit: int = 10) -> list[dict]:
    """Fetch recent orders for display in the Streamlit sidebar."""
    ensure_database()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, product_name, price, ordered_at FROM orders ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        rows = cursor.fetchall()
    return [
        {"id": r[0], "product_name": r[1], "price": r[2], "ordered_at": r[3]}
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def search_products(
    query: str = "",
    max_price: Optional[float] = None,
    is_organic: Optional[bool] = None,
    min_rating: Optional[float] = None,
) -> str:
    """
    Search the product database by keyword (matched against name, description, and category).
    Optionally filter by max_price, is_organic, and min_rating.
    Returns a JSON array of matching products including average_rating and review_count.
    """
    ensure_database()
    sql = "SELECT id, name, category, price, description, is_organic FROM products WHERE 1=1"
    params: list[Any] = []

    if query:
        sql += " AND (name LIKE ? OR description LIKE ? OR category LIKE ?)"
        like = f"%{query}%"
        params.extend([like, like, like])

    if max_price is not None:
        sql += " AND price <= ?"
        params.append(float(max_price))

    if is_organic is not None:
        sql += " AND is_organic = ?"
        params.append(1 if is_organic else 0)

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        rows = cursor.fetchall()

    product_ids = [row[0] for row in rows]
    ratings_list = get_ratings_for_products(product_ids)
    ratings_by_id = {r["product_id"]: r for r in ratings_list}

    products = []
    for row in rows:
        pid = row[0]
        rating_info = ratings_by_id.get(pid, {"average_rating": 0.0, "review_count": 0})
        avg_rating = rating_info["average_rating"]

        if min_rating is not None and avg_rating < float(min_rating):
            continue

        products.append(
            {
                "id": pid,
                "name": row[1],
                "category": row[2],
                "price": row[3],
                "description": row[4],
                "is_organic": bool(row[5]),
                "average_rating": avg_rating,
                "review_count": rating_info["review_count"],
            }
        )

    return json.dumps(products)


@tool
def get_rating(product_id: int) -> str:
    """
    Get the average customer rating and total review count for a single product by its integer ID.
    Returns a JSON object with: product_id, average_rating, review_count.
    """
    ensure_database()
    result = get_product_rating(int(product_id))
    return json.dumps(result)


@tool
def checkout(product_id: int) -> str:
    """
    Place an order for the given integer product ID. Saves the order to the database and returns
    a confirmation message with the order ID, product name, and price.
    """
    ensure_database()
    pid = int(product_id)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name, price FROM products WHERE id = ?", (pid,))
        row = cursor.fetchone()

        if not row:
            return f"Error: product with ID {pid} not found."

        name, price = row
        cursor.execute(
            "INSERT INTO orders (product_id, product_name, price) VALUES (?, ?, ?)",
            (pid, name, price),
        )
        order_id = cursor.lastrowid
        conn.commit()

    return (
        f"Order #{order_id} confirmed! '{name}' has been successfully ordered for ${price:.2f}. "
        f"Your order will arrive in 3-5 business days. Thank you for shopping with us!"
    )


@tool
def describe_product_image(image_path: str) -> str:
    """
    Analyze a product image and return its key attributes as a JSON object.
    Use this when the user uploads a photo of a product they are interested in.
    The returned attributes can be used directly with search_products.
    """
    if not os.path.exists(image_path):
        return json.dumps(
            {"error": "Image file is no longer available. Ask the user to upload it again."}
        )

    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode()

    ext = os.path.splitext(image_path)[1].lower().lstrip(".")
    mime_map = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
    }
    mime = mime_map.get(ext, "image/jpeg")

    message = HumanMessage(
        content=[
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{image_data}"},
            },
            {
                "type": "text",
                "text": (
                    "Look at this product image and extract its key attributes. "
                    "Return ONLY a JSON object with these fields:\n"
                    "- product_type: what kind of product it is (e.g. honey, olive oil, oats)\n"
                    "- search_query: a short keyword to search for it (e.g. 'honey', 'oats')\n"
                    "- is_organic: true if the label says organic, false if not, null if unclear\n"
                    "- description: one sentence describing the product"
                ),
            },
        ]
    )

    vision_llm = _get_vision_llm()
    response = vision_llm.invoke([message])
    return extract_text(response.content)


# ---------------------------------------------------------------------------
# Agent Factory
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful shopping assistant. Follow these rules strictly.

IMAGE SEARCH — when the user provides an image path:
1. Call describe_product_image with the path to identify the product.
2. Call search_products using the returned search_query (and is_organic only if true or false; omit if null). If no results match with is_organic set, retry search_products with only search_query.
3. Present the results using the BROWSING format below.

BROWSING — when the user describes what they want to buy:
1. Call search_products ONCE with the appropriate query, max_price, is_organic, and min_rating filters. It already returns average_rating and review_count for every product, so you do not need to call get_rating separately unless the user specifically asks about one product's reviews.
2. Present qualifying products as a numbered list. For each item use this exact format (plain text, no backticks, no code blocks, no bold, no italic):

   #{number}. {name} (ID:{product_id}) — ${price} ★{rating} — {organic or non-organic}

   Add a blank line between each product entry for readability. Always include (ID:X) so you can reference it later.
3. If only one product qualifies, still show it in the list and ask: 'Would you like to order it? Just say yes or give me the number.'
4. Do NOT call checkout at this stage.

ORDERING — when the user confirms they want to buy (e.g. 'yes', 'sure', 'go ahead', 'order number 2', 'the first one', 'get me #3'):
1. Look at your previous message to find the (ID:X) for the chosen product (if only one was listed and the user says 'yes', use that product's ID).
2. Call checkout with that product_id (the number from (ID:X)).
3. Confirm the order to the user in plain text.

Never place an order unless the user explicitly confirms. Never guess a product_id — always take it from the (ID:X) in your own previous message."""


def build_agent():
    """Initialize SQLite and return a compiled LangChain shopping agent."""
    ensure_database()
    model_name = os.getenv("GROQ_TEXT_MODEL", DEFAULT_TEXT_MODEL)
    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": 0,
        "max_retries": 2,
        "api_key": _get_api_key(),
    }
    if "qwen" in model_name.lower():
        llm_kwargs["reasoning_format"] = "hidden"

    llm = ChatGroq(**llm_kwargs)
    return create_agent(
        tools=[search_products, get_rating, checkout, describe_product_image],
        model=llm,
        system_prompt=SYSTEM_PROMPT,
    )


if __name__ == "__main__":
    agent = build_agent()
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "I want to buy organic honey with 4.5+ rating and less than $20 price.",
                }
            ]
        }
    )
    print(extract_text(result["messages"][-1].content))
