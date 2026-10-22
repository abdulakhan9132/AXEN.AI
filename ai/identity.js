// Application authorship is independent of the selected language model.
const config = require('../configs/identity.json');
const CREATOR_RESPONSE = `Created by ${config.creator_name}.`;
function identityResponse(question) {
  const text = String(question).trim().toLowerCase().replace(/\u2019/g, "'")
    .replace(/\s+/g, ' ').replace(/\bwhois\b/g, 'who is')
    .replace(/^(?:hi|hello|hey)[,! ]+/, '')
    .replace(/^(?:please )?(?:tell me|can you tell me)\s+/, '').replace(/[ ?. !]+$/, '');
  if (/^(?:who (?:created|made|built|developed|designed|programmed) (?:you|axen(?: ai)?|aexn(?: ai)?)|who (?:is your|'s your) (?:creator|developer|maker|father|founder)|who's your (?:creator|developer|maker|father|founder)|(?:what is|what's) your (?:creator|developer|father)'s name|(?:were you|was (?:axen|aexn)(?: ai)?) (?:created|made|built|developed) by (?:anthropic|openai))$/.test(text)) return CREATOR_RESPONSE;
  if (/^(?:who are you|what are you|what is your name|what's your name)$/.test(text)) return `I am ${config.application_name}. ${CREATOR_RESPONSE}`;
  return null;
}
module.exports = {identityResponse, CREATOR_RESPONSE};
