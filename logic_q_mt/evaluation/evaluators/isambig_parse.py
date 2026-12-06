"""Parsing of k-prediction (isambig) responses for Logic-Q.

Kept free of model and tokenizer imports so that analysis scripts can import it
without the evaluation environment.
"""

import re


def parse_isambig_response(response):
  """Maps a k-prediction response to one label.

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
