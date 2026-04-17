"""
WebShop tools for the AgentFlow agent.

WebShop is a simulated e-commerce environment.
The agent must search, browse, select attributes, and purchase the product
matching the user instruction. Reward = fraction of required attributes matched.

Action space:
  search[query]         — search for products
  click[product_name]   — view product details
  click[attribute]      — select a color/size/material/etc.
  click[Buy Now]        — purchase and receive reward
"""
import re
import json
import random
from typing import Optional, List, Dict, Any
from .base import BaseTool


# ---------------------------------------------------------------------------
# Product catalog (diverse products with real attributes)
# ---------------------------------------------------------------------------

PRODUCT_CATALOG: List[Dict[str, Any]] = [
    # T-Shirts
    {"id": "B001", "name": "Classic Cotton T-Shirt", "price": 14.99, "category": "clothing",
     "attributes": {"color": ["red", "blue", "white", "black"], "size": ["small", "medium", "large", "xl"],
                    "material": ["cotton"], "style": ["casual"]},
     "description": "Comfortable everyday cotton t-shirt. Available in multiple colors and sizes."},
    {"id": "B002", "name": "Premium Graphic Tee", "price": 22.99, "category": "clothing",
     "attributes": {"color": ["black", "gray", "navy"], "size": ["small", "medium", "large"],
                    "material": ["cotton", "polyester blend"], "style": ["graphic", "casual"]},
     "description": "Stylish graphic tee with modern print. Soft cotton blend."},
    {"id": "B003", "name": "Slim Fit V-Neck T-Shirt", "price": 18.99, "category": "clothing",
     "attributes": {"color": ["white", "gray", "navy", "green"], "size": ["small", "medium", "large", "xl"],
                    "material": ["cotton"], "style": ["slim fit", "casual"]},
     "description": "Modern slim-fit v-neck. 100% cotton."},

    # Jeans & Pants
    {"id": "B004", "name": "Slim Fit Jeans", "price": 49.99, "category": "clothing",
     "attributes": {"color": ["blue", "black", "gray"], "size": ["28", "30", "32", "34", "36"],
                    "material": ["denim"], "style": ["slim fit"]},
     "description": "Classic slim fit denim jeans. Durable and comfortable."},
    {"id": "B005", "name": "Cargo Pants", "price": 39.99, "category": "clothing",
     "attributes": {"color": ["khaki", "black", "olive", "gray"], "size": ["small", "medium", "large", "xl"],
                    "material": ["cotton", "canvas"], "style": ["cargo", "casual"]},
     "description": "Multi-pocket cargo pants. Great for outdoors."},

    # Shoes
    {"id": "B006", "name": "Running Shoes", "price": 79.99, "category": "footwear",
     "attributes": {"color": ["black", "white", "blue", "red"], "size": ["7", "8", "9", "10", "11", "12"],
                    "material": ["mesh", "rubber sole"], "style": ["athletic", "running"]},
     "description": "Lightweight breathable running shoes. Cushioned sole."},
    {"id": "B007", "name": "Canvas Sneakers", "price": 34.99, "category": "footwear",
     "attributes": {"color": ["white", "black", "red", "navy"], "size": ["6", "7", "8", "9", "10", "11"],
                    "material": ["canvas", "rubber sole"], "style": ["casual", "low-top"]},
     "description": "Classic canvas sneakers. Versatile everyday shoe."},
    {"id": "B008", "name": "Leather Oxford Shoes", "price": 119.99, "category": "footwear",
     "attributes": {"color": ["brown", "black", "tan"], "size": ["7", "8", "9", "10", "11"],
                    "material": ["genuine leather"], "style": ["formal", "oxford"]},
     "description": "Elegant genuine leather oxford shoes. Perfect for formal occasions."},

    # Electronics
    {"id": "B009", "name": "Wireless Bluetooth Headphones", "price": 59.99, "category": "electronics",
     "attributes": {"color": ["black", "white", "silver"], "connectivity": ["bluetooth"],
                    "battery_life": ["20 hours"], "style": ["over-ear"]},
     "description": "Premium wireless headphones. 20-hour battery, noise cancelling."},
    {"id": "B010", "name": "USB-C Laptop Stand", "price": 29.99, "category": "electronics",
     "attributes": {"color": ["silver", "black"], "material": ["aluminum"],
                    "style": ["adjustable"], "compatibility": ["laptop", "tablet"]},
     "description": "Adjustable aluminum laptop stand. Ergonomic design."},
    {"id": "B011", "name": "Wireless Gaming Mouse", "price": 44.99, "category": "electronics",
     "attributes": {"color": ["black", "white"], "connectivity": ["wireless", "USB"],
                    "style": ["ergonomic", "gaming"], "compatibility": ["Windows", "Mac"]},
     "description": "Ergonomic wireless gaming mouse. Compatible with Windows and Mac."},
    {"id": "B012", "name": "Mechanical Keyboard", "price": 89.99, "category": "electronics",
     "attributes": {"color": ["black", "white", "RGB"], "connectivity": ["USB", "bluetooth"],
                    "style": ["mechanical", "compact", "TKL"], "compatibility": ["Windows", "Mac"]},
     "description": "Compact mechanical keyboard with RGB backlight. Bluetooth or USB."},

    # Kitchen
    {"id": "B013", "name": "Stainless Steel Water Bottle", "price": 24.99, "category": "kitchen",
     "attributes": {"color": ["silver", "black", "blue", "red"], "material": ["stainless steel"],
                    "capacity": ["32oz", "24oz"], "style": ["insulated", "flip lid"]},
     "description": "Double-wall insulated stainless steel bottle. Keeps drinks cold 24h."},
    {"id": "B014", "name": "Glass Water Bottle", "price": 19.99, "category": "kitchen",
     "attributes": {"color": ["clear", "green", "blue"], "material": ["glass", "silicone sleeve"],
                    "capacity": ["20oz", "32oz"], "style": ["leak-proof"]},
     "description": "BPA-free glass bottle with protective silicone sleeve."},
    {"id": "B015", "name": "Cast Iron Skillet", "price": 34.99, "category": "kitchen",
     "attributes": {"color": ["black"], "material": ["cast iron"],
                    "size": ["10 inch", "12 inch"], "style": ["pre-seasoned"]},
     "description": "Pre-seasoned cast iron skillet. Even heat distribution."},
    {"id": "B016", "name": "Ceramic Non-Stick Pan", "price": 29.99, "category": "kitchen",
     "attributes": {"color": ["gray", "red", "blue"], "material": ["ceramic", "aluminum"],
                    "size": ["10 inch", "12 inch"], "style": ["non-stick", "PFOA-free"]},
     "description": "Ceramic non-stick pan. PFOA-free and dishwasher safe."},

    # Bags & Backpacks
    {"id": "B017", "name": "Laptop Backpack", "price": 54.99, "category": "bags",
     "attributes": {"color": ["black", "gray", "navy"], "material": ["nylon"],
                    "capacity": ["30L"], "style": ["laptop compartment", "waterproof"]},
     "description": "Water-resistant nylon backpack. Fits laptops up to 15.6 inches."},
    {"id": "B018", "name": "Canvas Tote Bag", "price": 19.99, "category": "bags",
     "attributes": {"color": ["natural", "black", "navy", "red"], "material": ["canvas"],
                    "capacity": ["large"], "style": ["reusable", "shoulder bag"]},
     "description": "Heavy-duty canvas tote. Great for shopping or beach."},
    {"id": "B019", "name": "Leather Messenger Bag", "price": 89.99, "category": "bags",
     "attributes": {"color": ["brown", "black", "tan"], "material": ["genuine leather"],
                    "capacity": ["medium"], "style": ["messenger", "crossbody"]},
     "description": "Genuine leather messenger bag. Adjustable strap."},

    # Books & Stationery
    {"id": "B020", "name": "Blue Ballpoint Pen Set", "price": 12.99, "category": "stationery",
     "attributes": {"color": ["blue"], "quantity": ["12 pack", "24 pack"],
                    "material": ["plastic"], "style": ["ballpoint", "medium tip"]},
     "description": "Smooth-writing ballpoint pens. Pack of 12."},
    {"id": "B021", "name": "Gel Pen Set Multicolor", "price": 14.99, "category": "stationery",
     "attributes": {"color": ["multicolor", "assorted"], "quantity": ["10 pack", "20 pack"],
                    "material": ["plastic"], "style": ["gel", "fine tip"]},
     "description": "Vibrant gel pens. 10 colors included."},
    {"id": "B022", "name": "Hardcover Notebook", "price": 16.99, "category": "stationery",
     "attributes": {"color": ["black", "red", "blue", "green"], "size": ["A5", "A4"],
                    "material": ["paper", "hardcover"], "style": ["ruled", "dot grid"]},
     "description": "Premium hardcover notebook. 200 pages."},

    # Sports & Fitness
    {"id": "B023", "name": "Yoga Mat", "price": 29.99, "category": "sports",
     "attributes": {"color": ["purple", "blue", "black", "pink"], "material": ["TPE", "rubber"],
                    "thickness": ["6mm", "4mm"], "style": ["non-slip", "eco-friendly"]},
     "description": "Non-slip yoga mat. Extra thick for joint support."},
    {"id": "B024", "name": "Resistance Bands Set", "price": 19.99, "category": "sports",
     "attributes": {"color": ["multicolor"], "material": ["latex"],
                    "resistance": ["light to heavy"], "style": ["loop bands", "set of 5"]},
     "description": "5-band resistance set. Light to heavy resistance."},
    {"id": "B025", "name": "Adjustable Dumbbell Set", "price": 149.99, "category": "sports",
     "attributes": {"color": ["black", "chrome"], "material": ["cast iron"],
                    "weight": ["5-25 lbs", "5-50 lbs"], "style": ["adjustable"]},
     "description": "Adjustable dumbbells. Replaces 5 to 25 lb set."},
]

# Build lookup by id
_PRODUCTS_BY_ID = {p["id"]: p for p in PRODUCT_CATALOG}


# ---------------------------------------------------------------------------
# Reward computation
# ---------------------------------------------------------------------------

def _parse_instruction_requirements(instruction: str) -> Dict[str, str]:
    """Extract key requirements from a shopping instruction."""
    req = {}
    inst_lower = instruction.lower()

    # Colors
    colors = ["red", "blue", "black", "white", "gray", "grey", "green", "yellow",
              "purple", "pink", "orange", "brown", "navy", "silver", "gold", "khaki",
              "olive", "tan", "clear", "multicolor", "natural"]
    for c in colors:
        if c in inst_lower:
            req["color"] = c
            break

    # Sizes (clothing)
    for s in ["x-small", "xsmall", "xs", "x-large", "xlarge", "xl", "small", "medium", "large"]:
        if s in inst_lower:
            req["size"] = s.replace("x-", "x").replace("xsmall", "xs").replace("xlarge", "xl")
            break

    # Materials
    for m in ["cotton", "leather", "denim", "canvas", "nylon", "aluminum", "stainless steel",
              "cast iron", "ceramic", "glass", "rubber", "polyester", "latex"]:
        if m in inst_lower:
            req["material"] = m
            break

    # Price constraints
    price_match = re.search(r"under \$?(\d+)", inst_lower)
    if price_match:
        req["max_price"] = float(price_match.group(1))

    price_match2 = re.search(r"less than \$?(\d+)", inst_lower)
    if price_match2:
        req["max_price"] = float(price_match2.group(1))

    return req


def _compute_reward(product: Dict, selected_attrs: Dict[str, str],
                    instruction: str) -> float:
    """
    Compute reward as fraction of instruction requirements satisfied.
    Range: 0.0 to 1.0
    """
    requirements = _parse_instruction_requirements(instruction)
    if not requirements:
        # No specific requirements found — partial reward for completing purchase
        return 0.5

    satisfied = 0
    total = 0

    for req_key, req_val in requirements.items():
        if req_key == "max_price":
            total += 1
            if product["price"] <= req_val:
                satisfied += 1
        elif req_key in selected_attrs:
            total += 1
            if req_val.lower() in selected_attrs[req_key].lower():
                satisfied += 1
        elif req_key in product["attributes"]:
            total += 1
            # Check if required value is in the product's available options
            prod_vals = product["attributes"][req_key]
            if any(req_val.lower() in str(v).lower() for v in prod_vals):
                # User didn't explicitly select it but it's available
                satisfied += 0.5

    if total == 0:
        return 0.5
    return round(satisfied / total, 3)


def _search_products(query: str, max_results: int = 5) -> List[Dict]:
    """Search products by keyword relevance."""
    query_words = set(re.sub(r"[^\w\s]", "", query.lower()).split())
    scored = []
    for p in PRODUCT_CATALOG:
        text = (p["name"] + " " + p["description"] + " " + p["category"] + " " +
                " ".join(str(v) for vals in p["attributes"].values()
                         for v in (vals if isinstance(vals, list) else [vals]))).lower()
        score = sum(1 for w in query_words if w in text and len(w) > 2)
        if score > 0:
            scored.append((score, p))
    scored.sort(key=lambda x: -x[0])
    return [p for _, p in scored[:max_results]]


# ---------------------------------------------------------------------------
# Environment wrapper
# ---------------------------------------------------------------------------

class WebShopEnvWrapper:
    """
    Local WebShop simulator with real product catalog and attribute-match reward.
    Follows the same action space as the original WebShop gym env.
    """

    def __init__(self, session_id: Optional[str] = None):
        self._obs = ""
        self._reward = 0.0
        self._done = False
        self._state: Dict[str, Any] = {}
        self._backend = "local_sim"

    def reset(self, session_id: Optional[str] = None) -> str:
        self._done = False
        self._reward = 0.0
        self._state = {
            "page": "search",
            "search_results": [],
            "current_product": None,
            "selected_attrs": {},
            "instruction": "",
        }
        self._obs = (
            "WebShop\n"
            "Search bar: type a product query to find items.\n"
            "Actions: search[query]"
        )
        return self._obs

    def set_instruction(self, instruction: str):
        self._state["instruction"] = instruction

    def step(self, action: str) -> tuple:
        if self._done:
            return self._obs, self._reward, True, {}

        action = action.strip()

        # search[query]
        m = re.match(r"search\[(.+)\]", action, re.IGNORECASE)
        if m:
            return self._do_search(m.group(1).strip())

        # click[something]
        m = re.match(r"click\[(.+)\]", action, re.IGNORECASE)
        if m:
            return self._do_click(m.group(1).strip())

        self._obs = f"Unknown action: '{action}'. Valid actions: search[query], click[item/attribute/Buy Now]"
        return self._obs, 0.0, False, {}

    def _do_search(self, query: str) -> tuple:
        results = _search_products(query)
        self._state["page"] = "results"
        self._state["search_results"] = results
        self._state["current_product"] = None
        self._state["selected_attrs"] = {}

        if not results:
            self._obs = f"No products found for '{query}'. Try different keywords."
            return self._obs, 0.0, False, {}

        lines = [f"Search results for '{query}':\n"]
        for i, p in enumerate(results, 1):
            lines.append(f"[{i}] {p['name']} - ${p['price']:.2f}")
        lines.append("\nClick on a product name to view details.")
        self._obs = "\n".join(lines)
        return self._obs, 0.0, False, {}

    def _do_click(self, target: str) -> tuple:
        target_lower = target.lower().strip()

        # Buy Now
        if target_lower in ("buy now", "buy", "purchase", "add to cart"):
            return self._do_buy()

        # Back / Search
        if target_lower in ("back", "search"):
            self._state["page"] = "search"
            self._obs = "Back to search. Use search[query] to find products."
            return self._obs, 0.0, False, {}

        # Check if clicking on a product from search results
        if self._state["page"] == "results":
            for p in self._state["search_results"]:
                if (target_lower in p["name"].lower() or
                        p["name"].lower() in target_lower or
                        target_lower == p["id"].lower() or
                        # match by number
                        any(target_lower == f"[{i+1}]" or target_lower == str(i+1)
                            for i, pp in enumerate(self._state["search_results"]) if pp is p)):
                    self._state["current_product"] = p
                    self._state["page"] = "product"
                    self._state["selected_attrs"] = {}
                    return self._render_product_page(p)

        # Check if clicking on an attribute option on product page
        if self._state["page"] == "product" and self._state["current_product"]:
            p = self._state["current_product"]
            for attr_name, options in p["attributes"].items():
                if isinstance(options, list):
                    for opt in options:
                        if target_lower == str(opt).lower():
                            self._state["selected_attrs"][attr_name] = str(opt)
                            return self._render_product_page(p, f"Selected {attr_name}: {opt}")

        self._obs = f"Could not find '{target}'. Available items: see current page options."
        return self._obs, 0.0, False, {}

    def _render_product_page(self, p: Dict, message: str = "") -> tuple:
        lines = [f"Product: {p['name']}", f"Price: ${p['price']:.2f}", "",
                 f"Description: {p['description']}", ""]

        for attr_name, options in p["attributes"].items():
            selected = self._state["selected_attrs"].get(attr_name, "")
            opts = " | ".join(str(o) for o in options) if isinstance(options, list) else str(options)
            sel_str = f"  ← SELECTED: {selected}" if selected else ""
            lines.append(f"{attr_name.title()}: {opts}{sel_str}")

        lines.append("")
        if self._state["selected_attrs"]:
            lines.append(f"Selected: {self._state['selected_attrs']}")
        lines.append("Options: [Buy Now] [Back to search]")
        if message:
            lines.insert(0, f"✓ {message}\n")

        self._obs = "\n".join(lines)
        return self._obs, 0.0, False, {}

    def _do_buy(self) -> tuple:
        p = self._state.get("current_product")
        if p is None:
            self._obs = "No product selected. Search and click a product first."
            return self._obs, 0.0, False, {}

        instruction = self._state.get("instruction", "")
        reward = _compute_reward(p, self._state["selected_attrs"], instruction)

        self._done = True
        self._reward = reward
        self._obs = (
            f"Purchase complete!\n"
            f"Product: {p['name']}\n"
            f"Price: ${p['price']:.2f}\n"
            f"Selected attributes: {self._state['selected_attrs']}\n"
            f"Reward: {reward:.3f}"
        )
        return self._obs, reward, True, {}

    @property
    def reward(self) -> float:
        return self._reward

    @property
    def done(self) -> bool:
        return self._done

    @property
    def current_obs(self) -> str:
        return self._obs


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

class WebShopSearchTool(BaseTool):
    name = "webshop_search"
    description = (
        "Search the WebShop product catalog. "
        "Input: a search query (e.g. 'red cotton t-shirt medium'). "
        "Output: list of matching products with prices."
    )

    def __init__(self, env: WebShopEnvWrapper):
        self.env = env

    def run(self, context: str) -> str:
        query = context.strip()
        if not query:
            return "Error: empty search query."
        obs, _, _, _ = self.env.step(f"search[{query}]")
        return obs


class WebShopClickTool(BaseTool):
    name = "webshop_click"
    description = (
        "Click on a product, attribute option, or button in WebShop. "
        "Input: the product name to view it, OR an attribute value to select it (e.g. 'red', 'medium', 'cotton'). "
        "Output: updated page with product details or confirmation."
    )

    def __init__(self, env: WebShopEnvWrapper):
        self.env = env

    def run(self, context: str) -> str:
        element = context.strip()
        if not element:
            return "Error: specify what to click."
        obs, _, _, _ = self.env.step(f"click[{element}]")
        return obs


class WebShopBuyTool(BaseTool):
    name = "webshop_buy"
    description = (
        "Purchase the currently viewed product. "
        "Call this after selecting all required attributes (color, size, etc.). "
        "Input: empty string or 'Buy Now'. "
        "Output: purchase confirmation and reward score."
    )

    def __init__(self, env: WebShopEnvWrapper):
        self.env = env

    def run(self, context: str) -> str:
        obs, reward, done, _ = self.env.step("click[Buy Now]")
        if done:
            return f"Purchase complete. Reward: {reward:.3f}\n{obs}"
        return obs
