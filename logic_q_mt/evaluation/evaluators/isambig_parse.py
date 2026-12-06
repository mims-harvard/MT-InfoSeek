"""Parsing of k-prediction (isambig) responses for Logic-Q.

Kept free of model and tokenizer imports so that analysis scripts can import it
without the evaluation environment.
"""

import re


def _final_answer_line_label(text):
  """Label given by the last non-empty line of `text` if it is a valid answer line, else None."""
  lines = [ln for ln in text.lower().splitlines() if ln.strip()]
  if not lines or "answer:" not in lines[-1]:
    return None
  rest = lines[-1].split("answer:")[-1].strip().strip('"*`').strip().rstrip(".").strip('"*`').strip()
  if re.match(r"no\b", rest):
    return "no"
  if rest.startswith("yes, but not sure") or rest.startswith("not sure"):
    return "not sure"
  m = re.match(r"([1-4])\b", rest)
  if m:
    return m.group(1)
  return None


def parse_isambig_response(response):
  """Maps a k-prediction response to one label.

  If the last non-empty line of the response is an answer line with a valid
  label ("Answer: No", "Answer: 1" to "Answer: 4", "Answer: Yes, but not sure
  about how many" or "Answer: Not sure"), that line gives the label. Otherwise
  the whole response is searched for an answer.

  Args:
    response: the model's final visible response (raw text).

  Returns:
    "no" (not ambiguous), "1" to "4" (number of missing attributes),
    "not sure" (ambiguous, count unknown) or "None" (no label found).
  """
  if response is None:
    response = ""
  # Same preprocessing as SimpleLogicEvaluator.evaluate_batch; applying it twice
  # gives the same result.
  if "End questioning" in response:
    response = "End questioning"
  else:
    response = response.split("Question:")[-1].strip()
  label = _final_answer_line_label(response)
  if label is not None:
    return label
  text = response.lower()

  number_match = re.findall(r"answer:\s*([1-4])\b", text)
  if number_match:
    return number_match[-1]
  # The word boundary keeps "answer: not sure" (and "answer: none") from
  # matching "no". The order of the "no" and not-sure tests is kept from the
  # original parser: a response that quotes the output format before its final
  # "Answer: No" contains "yes, but not sure" and must still parse to "no".
  if re.search(r"answer: no\b", text) or re.search(r"\bno\b.*ambiguous", text):
    return "no"
  if "yes, but not sure" in text or re.search(r"answer:\s*not sure\b", text):
    return "not sure"
  any_number = re.findall(r"\b([1-4])\b", text)
  if any_number:
    return any_number[-1]
  return "None"
