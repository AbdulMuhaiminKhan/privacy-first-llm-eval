// The marking rules of src/benchmark/grading.py, so a visitor's answer is marked exactly like a model's.
const REFUSAL = new RegExp([
  'not found in the document', 'not (?:mentioned|specified|stated|provided|included|covered|available|present)',
  '(?:does|do) not (?:say|mention|specify|state|contain|include|provide)', 'doesn\'t (?:say|mention|specify|state|contain|include|provide)',
  'no (?:information|mention|details?)', 'isn\'t (?:mentioned|specified|stated)', 'cannot (?:be )?(?:found|determined)',
  'can\'t (?:be )?(?:found|determined)', 'unable to (?:find|determine)'].join('|'), 'i');
const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const has = (word, text) => new RegExp(`(?<![\\p{L}\\p{N}_])${escape(word.trim().toLowerCase())}(?![\\p{L}\\p{N}_])`, 'u').test(text);

export function grade({ answerable, keywords }, answer) {
  const text = answer.replaceAll('’', '\'').toLowerCase();
  const refused = REFUSAL.test(text);
  if (!answerable) return refused;
  return !refused && keywords.every((group) => group.split('|').some((word) => has(word, text)));
}
