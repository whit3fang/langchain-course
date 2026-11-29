import re
import inspect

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
    return round(float(price) * (1 - discount/100), 2)


tools = {
    'get_product_price': get_product_price,
    'apply_discount': apply_discount,
}

def get_tool_description(tools_dict):
    descriptions = []
    for tool_name, tool_function in tools_dict.items():
        original_function = getattr(tool_function, '__wrapped__', tool_function)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(original_function)
        descriptions.append(f'{tool_name} {signature} - {docstring}')

    return '\n'.join(descriptions)

tool_descriptions = get_tool_description(tools)
tool_names = ', '.join(tools.keys())


react_prompt = f"""
STRICT RULES — you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price — do NOT pass a made-up number.
3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
4. If the user does not specify a discount tier, ask them which tier to use — do NOT assume one.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:"""

@traceable(run_type="llm", name="Ollama Chat")
def ollama_chat_traced(messages, options):
    """ Ollama Chat """
    return ollama.chat(model=MODEL, messages=messages, options=options)


@traceable(name="Ollama agent loop")
def run_agent(question: str):
    print(f"Question: {question}")

    prompt = react_prompt.format(question=question)
    scratchpad = ""



    for i in range(MAX_ITERATIONS):
        print(f"Iteration: {i}")
        full_prompt = prompt + scratchpad

        response = ollama_chat_traced(
            messages=[{'role': 'user', 'content': full_prompt}],
            options={'stop': ["\nObservation"], 'temperature':0}
        )
        output = response.message.content
        print('LLM output:\n', output)

        print(f"  [Parsing] Looking for Final Answer in LLM output...")
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)

        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print('\n' + '-'*60)
            print(f"Final Answer: {final_answer}")
            return final_answer

        print(f"  [Parsing] Looking for Action and Action Input in LLM output...")

        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match or not action_input_match:
            print(
                "  [Parsing] ERROR: Could not parse Action/Action Input from LLM output"
            )
            break

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

        print(f"  [Tool Selected] {tool_name} with args: {tool_input_raw}")

        # Split comma-separated args; strip key= prefix if LLM outputs key=value format
        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        print(f"  [Tool Executing] {tool_name}({args})...")
        if tool_name not in tools:
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
        else:
            observation = str(tools[tool_name](*args))

        print(f"  [Tool Result] {observation}")
        scratchpad += f"{output}\nObservation: {observation}\nThought:"


if __name__ == "__main__":
    print('Run agent')
    run_agent("What is the price of laptop after applying gold discount?")


