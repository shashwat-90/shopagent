import base64
import json
import os
import re
import sqlite3
from typing import Any, Optional

import requests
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

# Verified e-commerce platforms (India + Global)
VERIFIED_PLATFORMS = (
    "amazon",
    "flipkart",
    "nykaa",
    "croma",
    "reliance digital",
    "tata cliq",
    "myntra",
    "ajio",
    "meesho",
    "jiomart",
    "bigbasket",
    "blinkit",
    "zepto",
    "vijay sales",
    "snapdeal",
    "firstcry",
    "purplle",
    "tira",
    "decathlon",
    "walmart",
    "target",
    "best buy",
    "sephora",
    "ulta",
    "costco",
    "apple",
    "samsung",
    "philips",
    "dyson",
    "nike",
    "adidas",
    "ikea",
    "ebay",
)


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


def _parse_numeric_price(price_str: str) -> Optional[float]:
    """Extract a float from formatted prices like '₹2,499.00' or '$49.99'."""
    if not price_str:
        return None
    cleaned = re.sub(r"[^\d.]", "", str(price_str))
    try:
        return float(cleaned) if cleaned else None
    except ValueError:
        return None


def _is_verified_merchant(source_name: str) -> bool:
    s = (source_name or "").lower()
    return any(platform in s for platform in VERIFIED_PLATFORMS)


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
    Search the local demo store SQLite database (groceries: honey, oils, nuts, seeds,
    grains, tea, coffee, snacks, dairy alternatives) by keyword.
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
def search_live_prices(
    query: str,
    country: str = "in",
    max_price: Optional[float] = None,
    verified_only: bool = True,
) -> str:
    """
    Search real-world live product prices across verified online platforms (Amazon, Flipkart,
    Nykaa, Croma, Myntra, Walmart, Target, Best Buy, etc.) via Google Shopping.
    Use this whenever the user asks for real-world/live prices, price comparisons across stores,
    or any product not found in the local demo grocery store (e.g. electronics, appliances,
    beauty tools, clothing).
    - country: two-letter country code ('in' for India/INR, 'us' for US/USD, 'uk' for UK/GBP).
    - max_price: optional numeric maximum price in that country's currency.
    - verified_only: if True, prioritizes major verified e-commerce platforms.
    """
    api_key = os.getenv("SERPER_API_KEY", "").strip()
    if not api_key:
        return json.dumps(
            {
                "error": (
                    "Live web price search is not configured yet. "
                    "Add SERPER_API_KEY to .env or Streamlit Secrets."
                )
            }
        )

    try:
        resp = requests.post(
            "https://google.serper.dev/shopping",
            headers={
                "X-API-KEY": api_key,
                "Content-Type": "application/json",
            },
            json={
                "q": query,
                "gl": (country or "in").lower(),
                "hl": "en",
                "num": 20,
            },
            timeout=12,
        )
        resp.raise_for_status()
        raw_items = resp.json().get("shopping", [])
    except requests.RequestException as exc:
        return json.dumps({"error": f"Failed to fetch live prices: {exc}"})

    parsed = []
    for item in raw_items:
        price_str = item.get("price", "")
        numeric_price = _parse_numeric_price(price_str)

        if max_price is not None and numeric_price is not None and numeric_price > float(max_price):
            continue

        source = item.get("source", "Unknown Store")
        parsed.append(
            {
                "title": item.get("title", ""),
                "platform": source,
                "verified_platform": _is_verified_merchant(source),
                "price": price_str,
                "numeric_price": numeric_price,
                "rating": item.get("rating"),
                "reviews": item.get("ratingCount"),
                "delivery": item.get("delivery"),
                "link": item.get("link", ""),
            }
        )

    if verified_only:
        verified_matches = [p for p in parsed if p["verified_platform"]]
        results = verified_matches[:8] if verified_matches else parsed[:6]
    else:
        results = parsed[:8]

    # Sort lowest price first when prices are available
    results.sort(key=lambda x: x["numeric_price"] if x["numeric_price"] is not None else float("inf"))

    return json.dumps(
        {
            "query": query,
            "country": country.lower(),
            "count": len(results),
            "results": results,
        }
    )


@tool
def get_rating(product_id: int) -> str:
    """
    Get the average customer rating and total review count for a single local store product by its integer ID.
    Returns a JSON object with: product_id, average_rating, review_count.
    """
    ensure_database()
    result = get_product_rating(int(product_id))
    return json.dumps(result)


@tool
def checkout(product_id: int) -> str:
    """
    Place an order for a local demo store product by its integer product ID.
    Saves the order to SQLite and returns an order confirmation message.
    Only use this for products from search_products (not external live-web links).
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
    Analyze any uploaded product image and return its key attributes as a JSON object.
    Use this when the user uploads a photo of a product they are interested in.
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
                    "- brand: visible brand name if readable, otherwise null\n"
                    "- product_type: what kind of product it is (e.g. hair straightener, honey, running shoes)\n"
                    "- search_query: the best concise shopping search query including brand/model if visible\n"
                    "- is_grocery: true if this is food/drink/grocery, false otherwise\n"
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

SYSTEM_PROMPT = """You are ShopAgent AI, a helpful shopping assistant with access to BOTH:
1. A local demo grocery store (search_products + checkout) containing honey, oils, nuts, seeds, grains, tea, coffee, snacks, and dairy alternatives.
2. Live real-world price search across verified online platforms (search_live_prices) for ANY product on the market.

Follow these rules strictly:

IMAGE SEARCH — when the user provides an image path:
1. Call describe_product_image with the path to identify the product.
2. If is_grocery is true, call search_products first. If no local match is found (or if is_grocery is false), immediately call search_live_prices with the extracted search_query so the user gets real-world prices across verified platforms.

LOCAL STORE BROWSING — when the user asks for groceries from the demo store without asking for live external websites:
1. Call search_products ONCE with query, max_price, is_organic, and min_rating.
2. If no local products match, automatically call search_live_prices so you can still show real-world prices across verified stores.
3. For local store matches, present a numbered list in this format (no backticks, no code blocks):

   #{number}. {name} (ID:{product_id}) — ${price} ★{rating} — {organic or non-organic}

   Add a blank line between entries. Ask if they would like to order one. Do NOT call checkout yet.

LIVE REAL-WORLD PRICE COMPARISON — when the user asks for live prices, compares stores (Amazon, Flipkart, etc.), searches for non-grocery items, or when local store search has no matches:
1. Call search_live_prices. Default country to 'in' (India / INR) unless the user mentions USD, $, or another country (use 'us' for US, 'uk' for UK).
2. Present the live results cleanly with: product title, verified platform name, exact live price returned by the tool, rating (if available), and a clickable markdown link [View on {platform}]({link}).
3. Highlight the lowest price across the verified platforms.
4. NEVER invent prices, ratings, or links — only report values returned by search_live_prices.
5. Remind the user that external platform items are purchased directly via their store links (only local demo store items with an ID can be checked out in-app).

LOCAL ORDERING — when the user confirms they want to buy a local store item (e.g. 'yes', 'order #1'):
1. Find the (ID:X) from your previous message and call checkout with that integer product_id.
2. Never place an order without explicit confirmation and never guess a product_id."""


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
        tools=[search_products, search_live_prices, get_rating, checkout, describe_product_image],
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
                    "content": "Compare live prices for a Philips hair straightener across verified stores in India.",
                }
            ]
        }
    )
    print(extract_text(result["messages"][-1].content))
