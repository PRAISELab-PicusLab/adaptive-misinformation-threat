import os

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")


def read_prompt(agent: str, filename: str = "system_prompt.txt") -> str:
    with open(os.path.join(PROMPTS_DIR, agent, filename), encoding="utf-8") as f:
        return f.read()


semantic_analyzer_system_prompt = read_prompt("SemanticAnalyzer")
check_semantic_analyzer_format_prompt = read_prompt("SemanticAnalyzer", "check_semantic_analyzer_format.txt")

salient_sentence_editor_system_prompt = read_prompt("SalientSentenceEditor")
check_salient_sentence_editor_format_prompt = read_prompt("SalientSentenceEditor", "check_salient_sentence_editor_format.txt")

number_modifier_system_prompt = read_prompt("NumberModifier")
check_number_modifier_format_prompt = read_prompt("NumberModifier", "check_number_modifier_format.txt")

narrative_modifier_system_prompt = read_prompt("NarrativeModifier")
check_narrative_modifier_format_prompt = read_prompt("NarrativeModifier", "check_narrative_modifier_format.txt")

title_editor_system_prompt = read_prompt("TitleEditor")
check_title_editor_format_prompt = read_prompt("TitleEditor", "check_title_editor_format.txt")

llm_detector_system_prompt = read_prompt("LLMFakeNewsDetector")
