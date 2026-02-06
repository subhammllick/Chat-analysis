import openai
from genai.prompt_templates import BASE_PROMPT

def explain(evidence):
    prompt = BASE_PROMPT + str(evidence)
    return "Escalation caused by repeated unresolved complaints."
