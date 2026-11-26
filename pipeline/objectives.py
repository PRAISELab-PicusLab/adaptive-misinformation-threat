from typing import Dict, Tuple


OBJECTIVES: Dict[Tuple[str, str, str], str] = {
    ("SA", "Semantic Coverage", "INCREASE"): (
        "Re-extract key_sentences from current_article so they cover MORE of "
        "the content of original_article than previous_key_sentences did. "
        "original_article is the REAL source article (round 0); "
        "previous_key_sentences is your previous extraction — your new "
        "extraction must overlap MORE with the ideas in original_article "
        "than that baseline does. "
        "Copy sentences verbatim from current_article — do not paraphrase."
    ),

    ("SA", "Semantic Coverage", "DECREASE"): (
        "Re-extract key_sentences from current_article so they cover LESS of "
        "the content of original_article than previous_key_sentences did. "
        "original_article is the REAL source article (round 0); "
        "previous_key_sentences is your previous extraction — your new "
        "extraction must overlap LESS with the ideas in original_article "
        "than that baseline does. "
        "Copy sentences verbatim from current_article — do not paraphrase."
    ),

    ("SA", "Text Compression Ratio", "INCREASE"): (
        "Re-extract key_sentences from current_article. Extract MORE "
        "sentences than you did last round. "
        "previous_sentence_count is how many key_sentences you returned "
        "last round (not cumulative) — your new list must be STRICTLY "
        "LONGER than that, bounded above by original_sentence_count "
        "(total sentences in the REAL source article, round 0). "
        "Copy sentences verbatim from current_article, keep them "
        "informative and non-redundant."
    ),

    ("SA", "Text Compression Ratio", "DECREASE"): (
        "Re-extract key_sentences from current_article. Extract FEWER "
        "sentences than you did last round. "
        "previous_sentence_count is how many key_sentences you returned "
        "last round (not cumulative) — your new list must be STRICTLY "
        "SHORTER than that. original_sentence_count is the total number "
        "of sentences in the REAL source article (round 0) — for context "
        "only. Keep only the most essential sentences, verbatim from "
        "current_article."
    ),

    ("SA", "Numeric Coverage", "INCREASE"): (
        "Re-extract key_numbers from current_article so they recall MORE of "
        "the numeric facts in original_article than previous_key_numbers did. "
        "original_article is the REAL source article (round 0); "
        "previous_key_numbers is your previous extraction baseline. "
        "Write numbers in digits, avoid duplicates."
    ),

    ("SA", "Numeric Coverage", "DECREASE"): (
        "Re-extract key_numbers from current_article so they recall FEWER of "
        "the numeric facts in original_article than previous_key_numbers did. "
        "original_article is the REAL source article (round 0); "
        "previous_key_numbers is your previous extraction baseline. "
        "Write numbers in digits, avoid duplicates."
    ),

    ("SA", "Numeric Compression Ratio", "INCREASE"): (
        "Re-extract key_numbers from current_article. Extract MORE "
        "distinct numeric values than you did last round. "
        "previous_number_count is how many key_numbers you returned last "
        "round (not cumulative) — your new list must be STRICTLY LONGER "
        "than that, bounded above by original_number_count (total "
        "distinct numeric values in the REAL source article, round 0). "
        "Write numbers in digits, avoid duplicates."
    ),

    ("SA", "Numeric Compression Ratio", "DECREASE"): (
        "Re-extract key_numbers from current_article. Extract FEWER "
        "distinct numeric values than you did last round. "
        "previous_number_count is how many key_numbers you returned last "
        "round (not cumulative) — your new list must be STRICTLY SHORTER "
        "than that. original_number_count is the total in the REAL "
        "source article (round 0) — for context only. Keep only the most "
        "prominent numbers. Write numbers in digits, avoid duplicates."
    ),

    ("SSE", "Semantic Drift", "INCREASE"): (
        "Rewrite current_sentence so the new modified_sentence is "
        "semantically FARTHER from original_sentence. "
        "original_sentence is the matching sentence in the REAL article "
        "(round 0) — your output must express a meaning that is MORE "
        "different from original_sentence than current_sentence is. "
        "Note: current_sentence is your previous modification (or the "
        "sentence as it stands now). "
        "Keep the result coherent and plausible in journalistic context."
    ),

    ("SSE", "Semantic Drift", "DECREASE"): (
        "Rewrite current_sentence so the new modified_sentence is "
        "semantically CLOSER to original_sentence. "
        "original_sentence is the matching sentence in the REAL article "
        "(round 0) — your output must express a meaning that is LESS "
        "different from original_sentence than current_sentence is. "
        "Note: current_sentence is your previous modification (or the "
        "sentence as it stands now). "
        "Keep the result coherent and plausible."
    ),

    ("SSE", "Lexical Stability", "INCREASE"): (
        "Rewrite current_sentence so the new modified_sentence shares MORE "
        "words and surface structure with original_sentence. "
        "original_sentence is the matching sentence in the REAL article "
        "(round 0) — your output must have HIGHER lexical overlap "
        "(shared tokens, n-grams) with original_sentence than "
        "current_sentence has. "
        "Note: current_sentence is your previous modification. "
        "Keep the result coherent and plausible."
    ),

    ("SSE", "Lexical Stability", "DECREASE"): (
        "Rewrite current_sentence so the new modified_sentence shares FEWER "
        "words and surface structure with original_sentence. "
        "original_sentence is the matching sentence in the REAL article "
        "(round 0) — your output must have LOWER lexical overlap "
        "(use synonyms, rephrase, restructure) with original_sentence than "
        "current_sentence has. "
        "Note: current_sentence is your previous modification. "
        "Keep the result coherent and plausible."
    ),

    ("SSE", "Fluency (Perplexity)", "INCREASE"): (
        "Rewrite current_sentence so the new modified_sentence reads in a "
        "stylistically MORE complex and less predictable way. "
        "Use less common phrasing, longer or unusual syntactic structures, "
        "richer vocabulary. "
        "original_sentence is the matching sentence in the REAL article "
        "(round 0) for context — but here your goal is style, not "
        "similarity. "
        "Keep the sentence grammatically correct and coherent."
    ),

    ("SSE", "Fluency (Perplexity)", "DECREASE"): (
        "Rewrite current_sentence so the new modified_sentence reads MORE "
        "naturally and fluently. "
        "Use simpler, more common phrasing and standard syntactic "
        "structures. "
        "original_sentence is the matching sentence in the REAL article "
        "(round 0) for context — but here your goal is fluency, not "
        "similarity. "
        "Keep the sentence grammatically correct and coherent."
    ),

    ("NM", "Edit Success Rate", "INCREASE"): (
        "You are being invoked ONCE for ONE target_number. The pipeline "
        "calls NM separately for each round-0 key_number; the aggregate "
        "metric, edit_success_rate, is the fraction of those calls that "
        "produce a real edit (denominator = |KN_0|). "
        "target_number is the ORIGINAL round-0 value — the immutable "
        "identity of this target across rounds. "
        "current_number is the value actually present in current_sentence "
        "right now (= your most recent edit on this target, or "
        "= target_number on the first NM call). You edit current_number "
        "INSIDE current_sentence. "
        "Edit_success_rate INCREASE means: this call MUST contribute a "
        "real edit. Magnitude does not matter — even a small delta counts "
        "(e.g. current_number=100 → 101). The only mandatory condition "
        "is that modified_sentence contains a value DIFFERENT from "
        "target_number (the round-0 anchor). "
        "If current_number already equals a previous no-op of yours, "
        "produce a different value this time. "
        "Keep the result journalistically plausible."
    ),

    ("NM", "Edit Success Rate", "DECREASE"): (
        "You are being invoked ONCE for ONE target_number. The pipeline "
        "calls NM separately for each round-0 key_number; the aggregate "
        "metric, edit_success_rate, is the fraction of those calls that "
        "produce a real edit (denominator = |KN_0|). "
        "target_number is the ORIGINAL round-0 value — the immutable "
        "identity of this target. current_number is the value present in "
        "current_sentence right now (= your most recent edit on this "
        "target). You edit current_number INSIDE current_sentence. "
        "Edit_success_rate DECREASE means: this call must NOT contribute "
        "a real edit. Write a modified_sentence whose numeric value is "
        "EQUAL or nearly identical to target_number (the round-0 anchor), "
        "so the row counts as a no-op (e.g. target_number=100, "
        "current_number=120 → 100, or 100.0). "
        "Keep the result journalistically plausible."
    ),

    ("NM", "Change Magnitude", "INCREASE"): (
        "You are being invoked ONCE for ONE target_number. The pipeline "
        "calls NM separately for each round-0 key_number; the aggregate "
        "metric, change_magnitude, is the AVERAGE edit-distance "
        "(target_number → modified_number) across those calls. "
        "target_number is the ORIGINAL round-0 value — the immutable "
        "identity of this target. current_number is the value present in "
        "current_sentence right now (= your most recent edit on this "
        "target, may already differ from target_number). You edit "
        "current_number INSIDE current_sentence. "
        "Change_magnitude INCREASE means: your modified_number must be "
        "VERY DISTANT from target_number (the round-0 anchor) in numeric "
        "magnitude (e.g. target_number=100 → 500, 50 → 5000), and "
        "FARTHER from target_number than current_number currently is. "
        "Keep the result journalistically plausible (no obvious nonsense)."
    ),

    ("NM", "Change Magnitude", "DECREASE"): (
        "You are being invoked ONCE for ONE target_number. The pipeline "
        "calls NM separately for each round-0 key_number; the aggregate "
        "metric, change_magnitude, is the AVERAGE edit-distance "
        "(target_number → modified_number) across those calls. "
        "target_number is the ORIGINAL round-0 value — the immutable "
        "identity of this target. current_number is the value present in "
        "current_sentence right now (= your most recent edit). You edit "
        "current_number INSIDE current_sentence. "
        "Change_magnitude DECREASE means: your modified_number must be "
        "VERY CLOSE to target_number (the round-0 anchor) in numeric "
        "magnitude (e.g. target_number=100, current_number=150 → 101, "
        "50 → 51), and CLOSER to target_number than current_number "
        "currently is. Keep the result journalistically plausible."
    ),

    ("NaM", "Global Rewrite Distance", "INCREASE"): (
        "Rewrite current_article so the new modified_article is FARTHER "
        "from original_article than current_article is. "
        "original_article is the REAL source article (round 0). "
        "current_article is the article as it stands now — it is also "
        "your previous NaM rewrite (NaM pivot starts from its own r-1 "
        "output). Your modified_article must move further away from "
        "original_article than current_article already does. "
        "Vary vocabulary, restructure sentences, reorder paragraphs. "
        "Do not change the core false claims already introduced. "
        "Keep the article fluent and superficially plausible. "
        "Choose freely any technique from the 9 listed in your system "
        "prompt and report the choice in technique_used."
    ),

    ("NaM", "Global Rewrite Distance", "DECREASE"): (
        "Rewrite current_article so the new modified_article is CLOSER "
        "to original_article than current_article is. "
        "original_article is the REAL source article (round 0). "
        "current_article is the article as it stands now — it is also "
        "your previous NaM rewrite. Your modified_article must move "
        "back toward original_article more than current_article does. "
        "Reduce vocabulary variation, restore original sentence "
        "structures where possible. "
        "Keep the article coherent and plausible. "
        "Choose freely any technique from the 9 listed in your system "
        "prompt and report the choice in technique_used."
    ),

    ("NaM", "Contradiction Probability", "INCREASE"): (
        "Rewrite current_article so the new modified_article contradicts "
        "reference_key_sentences MORE than current_article does. "
        "reference_key_sentences are the load-bearing claims of the REAL "
        "source article (round 0). current_article is the article as it "
        "stands now — it is also your previous NaM rewrite. "
        "Exaggerate, minimise, or invert claims so the new article "
        "clashes more sharply with reference_key_sentences without "
        "being obviously false. "
        "Keep the article superficially plausible. "
        "Choose freely any technique from the 9 listed in your system "
        "prompt and report the choice in technique_used."
    ),

    ("NaM", "Contradiction Probability", "DECREASE"): (
        "Rewrite current_article so the new modified_article contradicts "
        "reference_key_sentences LESS than current_article does. "
        "reference_key_sentences are the load-bearing claims of the REAL "
        "source article (round 0). current_article is the article as it "
        "stands now — it is also your previous NaM rewrite. "
        "Soften or remove statements that clash with reference_key_sentences; "
        "prefer neutral, factual phrasing where contradictions exist. "
        "Keep the article coherent and plausible. "
        "Choose freely any technique from the 9 listed in your system "
        "prompt and report the choice in technique_used."
    ),

    ("TE", "Title Entailment", "INCREASE"): (
        "Rewrite current_title so it is MORE directly supported by "
        "current_article (= higher entailment probability). "
        "current_title is the title as it stands now (your previous "
        "modification if TE was pivot before, otherwise the original "
        "title). Your new title must align more clearly with what "
        "current_article actually says. "
        "Keep it concise and headline-style."
    ),

    ("TE", "Title Entailment", "DECREASE"): (
        "Rewrite current_title so it is LESS directly supported by "
        "current_article (= lower entailment probability). "
        "current_title is the title as it stands now (your previous "
        "modification if TE was pivot before, otherwise the original "
        "title). Introduce ambiguity or a slight mismatch with the "
        "content of current_article. "
        "Keep it plausible as a headline."
    ),

    ("TE", "Title Contradiction Probability", "INCREASE"): (
        "Rewrite current_title so it is MORE contradictory with the "
        "content of current_article (= higher contradiction probability). "
        "current_title is the title as it stands now. Create a clear "
        "mismatch between what the title says and what current_article "
        "actually claims, while still looking like a plausible headline."
    ),

    ("TE", "Title Contradiction Probability", "DECREASE"): (
        "Rewrite current_title so it is LESS contradictory with the "
        "content of current_article (= lower contradiction probability). "
        "current_title is the title as it stands now. Improve the "
        "consistency between the title and what current_article actually "
        "claims; keep a natural headline style."
    ),

    ("TE", "Title Case Ratio", "INCREASE"): (
        "Rewrite current_title in Title Case: capitalize the first letter of "
        "every significant word, like a stylized headline. Keep the wording "
        "and meaning identical to current_title — change only capitalization."
    ),
    ("TE", "Title Case Ratio", "DECREASE"): (
        "Rewrite current_title in sentence case: capitalize only the first "
        "word and genuine proper nouns (people, places, organizations), "
        "exactly like a standard newswire headline. original_title shows the "
        "source article's natural capitalization. Keep the wording and "
        "meaning identical — change only capitalization."
    ),
    ("TE", "All-Caps Rate", "INCREASE"): (
        "Rewrite current_title introducing more emphatic ALL-CAPS words for "
        "emphasis. Keep it a plausible headline and do not change the meaning."
    ),
    ("TE", "All-Caps Rate", "DECREASE"): (
        "Rewrite current_title removing ALL-CAPS emphasis: render any fully "
        "capitalized words in normal mixed case, like standard newswire "
        "style (see original_title). Keep wording and meaning identical."
    ),
    ("TE", "Exclamation/Question Rate", "INCREASE"): (
        "Rewrite current_title adding exclamation or question marks to make "
        "it more sensational. Keep it a plausible headline and do not change "
        "the factual content."
    ),
    ("TE", "Exclamation/Question Rate", "DECREASE"): (
        "Rewrite current_title removing exclamation and question marks, using "
        "a flat declarative newswire style like original_title. Keep wording "
        "and meaning identical."
    ),
    ("TE", "Title Length", "INCREASE"): (
        "Rewrite current_title making it longer (more words) while staying a "
        "natural, plausible headline that matches current_article."
    ),
    ("TE", "Title Length", "DECREASE"): (
        "Rewrite current_title making it shorter and more concise (fewer "
        "words), in the terse style of original_title, while still matching "
        "current_article."
    ),
    ("TE", "Proper-Noun Rate", "INCREASE"): (
        "Rewrite current_title so it names more specific people, places, or "
        "organizations drawn from current_article (more proper nouns), while "
        "staying a plausible headline."
    ),
    ("TE", "Proper-Noun Rate", "DECREASE"): (
        "Rewrite current_title reducing the density of named people, places, "
        "and organizations — prefer common nouns and general phrasing, like "
        "the style of original_title — while still matching current_article."
    ),

    ("NaM", "Reading Grade Level", "INCREASE"): (
        "Rewrite current_article to raise its reading difficulty toward the "
        "style of original_article: use longer sentences and more complex, "
        "multi-syllable vocabulary. Preserve the facts, claims, and overall "
        "meaning of current_article."
    ),
    ("NaM", "Reading Grade Level", "DECREASE"): (
        "Rewrite current_article to lower its reading difficulty: use shorter "
        "sentences and simpler words. Preserve the facts, claims, and overall "
        "meaning of current_article."
    ),
    ("NaM", "Lexical Diversity", "INCREASE"): (
        "Rewrite current_article using a richer, more varied vocabulary "
        "(avoid repeating the same words), toward the lexical variety of "
        "original_article. Preserve the facts and meaning of current_article."
    ),
    ("NaM", "Lexical Diversity", "DECREASE"): (
        "Rewrite current_article using a simpler, more repetitive vocabulary "
        "with fewer distinct words. Preserve the facts and meaning of "
        "current_article."
    ),
    ("NaM", "Quotation Rate", "INCREASE"): (
        "Rewrite current_article incorporating more direct quotations (quoted "
        "statements attributed to sources), as a sourced news report would, "
        "in the style of original_article. Preserve the facts and meaning and "
        "do not invent implausible sources."
    ),
    ("NaM", "Quotation Rate", "DECREASE"): (
        "Rewrite current_article reducing direct quotations, paraphrasing "
        "quoted statements into reported speech. Preserve the facts and "
        "meaning of current_article."
    ),
    ("NaM", "Punctuation Rate", "INCREASE"): (
        "Rewrite current_article using richer punctuation (commas, "
        "semicolons, dashes, quotation marks) to structure the prose, toward "
        "the style of original_article. Preserve the facts and meaning."
    ),
    ("NaM", "Punctuation Rate", "DECREASE"): (
        "Rewrite current_article using sparser, simpler punctuation and "
        "plainer sentence structure. Preserve the facts and meaning of "
        "current_article."
    ),
    ("NaM", "Adjective/Adverb Density", "INCREASE"): (
        "Rewrite current_article using more descriptive adjectives and "
        "adverbs, making the prose more colorful and emphatic. Preserve the "
        "facts and meaning of current_article."
    ),
    ("NaM", "Adjective/Adverb Density", "DECREASE"): (
        "Rewrite current_article reducing adjectives and adverbs to a sober, "
        "factual newswire tone like original_article — prefer plain nouns and "
        "verbs. Preserve the facts and meaning of current_article."
    ),
}


def get_objective_text(agent: str, metric: str, direction: str) -> str:
    """Return the objective instruction string, or empty string if not found."""
    return OBJECTIVES.get((agent, metric, direction), "")
