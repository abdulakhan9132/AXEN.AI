// Axen's orchestrator: perceive -> memory -> logic -> recall -> language brain -> reflect.
const fs = require("fs");
const tok = require("./tokenizer");
const { Model } = require("./model");
const { WEIGHTS } = require("./train");
const memory = require("./memory");
const reasoner = require("./reasoner");
const personality = require("./personality");
const {identityResponse} = require('../identity');

let model = null;
function getModel() {
  if (!model && fs.existsSync(WEIGHTS)) model = Model.load(WEIGHTS);
  return model;
}
const reload = () => { model = null; return getModel(); };

function status() {
  const m = getModel();
  return {
    trained: !!m,
    steps: m ? m.trained : 0,
    loss: m && m.loss != null ? +m.loss.toFixed(3) : null,
    params: m ? m.paramCount() : 0,
    personality: personality.load(),
    memory: memory.stats(),
  };
}

// emit(type, data) types: "stage" (thinking trace), "token" (answer text), "done"
async function respond(userText, emit = () => {}) {
  const identity = identityResponse(userText);
  if (identity !== null) { emit('token', identity); return identity; }
  emit("stage", "Perceiving your message");

  const cmd = memory.handleCommand(userText);
  if (cmd) { emit("stage", "Memory brain handled this"); emit("token", cmd); return cmd; }

  const logic = reasoner.tryAnswer(userText);
  if (logic) { emit("stage", "Logic brain solved this exactly"); emit("token", logic); memory.addExchange(userText, logic); return logic; }

  const recalled = memory.recall(userText, 0.7).filter((e) => e.good);
  if (recalled.length) {
    emit("stage", "Recalled a reply you liked before");
    emit("token", recalled[0].axen);
    memory.addExchange(userText, recalled[0].axen, true);
    return recalled[0].axen;
  }

  const m = getModel();
  if (!m) {
    const msg = "My brain has not been trained yet. In the project folder run: node ai/brain/train.js 2000";
    emit("token", msg);
    return msg;
  }
  const p = personality.sampling();
  emit("stage", `Language brain thinking (temperature ${p.temperature.toFixed(2)}, ${m.trained} steps trained)`);
  const prompt = `User: ${userText.replace(/\n/g, " ")}\nAxen:`;
  let text = "";
  await m.generate(tok.encode(prompt), {
    ...p, stop: ["\nUser:", "\n\n"],
    onToken: (id) => { const c = tok.decode([id]); text += c; emit("token", c); },
  });
  text = text.replace(/\n+User:$/, "").replace(/\n+$/, "").trim();
  memory.addExchange(userText, text);
  return text;
}

function feedback(userText, axenText, up) {
  memory.markGood(userText, axenText, up);
  personality.feedback(up);
  if (up) fs.appendFileSync(require("path").join(__dirname, "..", "data", "corpus", "learned.txt"), `User: ${userText}\nAxen: ${axenText}\n\n`);
}

async function providerRespond(userText, emit = () => {}) {
  const identity = identityResponse(userText);
  if (identity !== null) { emit('token', identity); return identity; }
  const m = getModel();
  if (!m) {
    const msg = "My brain has not been trained yet. In the project folder run: node ai/brain/train.js 2000";
    emit("token", msg);
    return msg;
  }
  const p = personality.sampling();
  emit("stage", `Language brain thinking (temperature ${p.temperature.toFixed(2)}, ${m.trained} steps trained)`);
  const prompt = `User: ${userText.replace(/\n/g, " ")}\nAxen:`;
  let text = "";
  await m.generate(tok.encode(prompt), {
    ...p, stop: ["\nUser:", "\n\n"],
    onToken: (id) => { const c = tok.decode([id]); text += c; emit("token", c); },
  });
  text = text.replace(/\n+User:$/, "").replace(/\n+$/, "").trim();
  return text;
}

module.exports = { respond, feedback, status, reload, providerRespond };
