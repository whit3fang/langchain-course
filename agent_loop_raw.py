from dotenv import load_dotenv
load_dotenv()

import ollama
from langsmith import traceable

MAX_ITERATIONS = 5

MODEL = "qwen3.5:2b"

DISCOUNT_BY_TIER = {
    'gold': 23,
    'silver': 12,
    'bronze': 5
}

tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Lookup the price of a product in the catalog",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'"
                    },
                },
                "required": ["product"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "The price of the product in the catalog",
                    },
                    "discount_tier": {
                        "type": "string",
                        "description": "Discount tier: gold, silver or bronze",
                    }
                },
                "required": ["price", "discount_tier"]
            }
        }
    }
]

@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """ Lookup the price of a product in the catalog."""
    print(f">> Execute get_product_price(product={product})")
    prices = {"laptop": 1299.99, "headphone": 149.99, "keyboard": 59.99}
    return prices.get(product, 0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """ Apply the price of a product in the catalog, and return the final price."""
    print(f">> Execute apply_product(price={price}) tier={discount_tier}")
    discount = DISCOUNT_BY_TIER.get(discount_tier, 0)
    return round(price * (1 - discount/100), 2)


@traceable(run_type="llm", name="Ollama Chat")
def ollama_chat_traced(messages):
    """ Ollama Chat """
    return ollama.chat(model=MODEL, tools=tools_for_llm, messages=messages)


@traceable(name="Ollama agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {
        'get_product_price': get_product_price,
        'apply_discount': apply_discount,
    }

    print(f"Question: {question}")



    messages = [
        {
            'role': 'system',
            'content': (
                "You are a helpful shopping assistant."
                "You have access to a product catalog tool "
                "and discount tool. The products are generic so they do not have a name or model.\n\n"
                "STRICT RULES - you must follow these exactly:\n"
                "1. NEVER guess or assume any product price."
                "You MUST call get_product_price first to get the real price"
                "Do not ask for specific name or model of the product.\n"
                "2. Only call apply_discount AFTER you have received the price from get_product_price"
                " Pass the exact price returned by get_product_price - do NOT pass a made-up number\n"
                "3. NEVER calculate discount yourself using math."
                "Always use the apply_discount tool/n"
                "4. If the user does not provide a discount tier"
                " ask them which tier to use - do NOT assume one."
            )
        },
        {'role': 'user', 'content': question},
    ]

    for i in range(MAX_ITERATIONS):
        print(f"Iteration: {i}")
        response = ollama_chat_traced(messages=messages)
        ai_message = response.message

        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"Final answer: {ai_message.content}")
            return

        tool_call = tool_calls[0]

        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments

        print(f"[Tool selected]: {tool_name} with args: {tool_args}")

        tool = tools_dict.get(tool_name)

        if tool is None:
            raise ValueError(f"Tool {tool_name} not found")

        observation = tool(**tool_args)

        print(f"[Tool Result]: {observation}")
        print('type of observation:', type(observation))
        messages.append(ai_message)
        messages.append({
            'role': 'tool',
            'content': str(observation),
        })

if __name__ == "__main__":
    print('Run agent')
    run_agent("What is the price of laptop after applying gold discount?")


