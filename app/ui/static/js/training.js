/* Native-model training controls; rendered entirely with safe DOM text. */
(() => {
  'use strict';
  document.addEventListener('DOMContentLoaded', () => {
    const parent = document.querySelector('#view-evolution .evolution-panel-container');
    if (!parent) return;
    const make = (tag, text, parentNode) => {
      const node = document.createElement(tag);
      if (text !== undefined) node.textContent = text;
      if (parentNode) parentNode.appendChild(node);
      return node;
    };
    const panel = make('section', undefined, parent); panel.className = 'autonomy-panel';
    make('h3', 'Native PyTorch training', panel);
    make('p', 'Train a separate candidate from approved data. Review held-out results before deployment. Deployment and rollback require restarting AXEN.', panel);
    const reviewerLabel = make('label', 'Dataset approver / model reviewer ', panel);
    const reviewer = make('input', undefined, reviewerLabel);
    reviewer.placeholder = 'Your name'; reviewer.maxLength = 120;
    const options = make('details', undefined, panel);
    make('summary', 'Training configuration (JSON)', options);
    const config = make('textarea', undefined, options);
    config.rows = 12; config.style.width = '100%';
    config.setAttribute('aria-label', 'Native training configuration');
    config.value = JSON.stringify({dataset_dir: 'training/axen_native', epochs: 3,
      batch_size: 1, gradient_accumulation_steps: 4, learning_rate: 0.0003,
      max_steps: 100, context_length: 64, device: 'auto', precision: 'fp32'}, null, 2);
    const actions = make('div', undefined, panel); actions.className = 'autonomy-controls';
    const start = make('button', 'Start candidate training', actions);
    const label = make('label', 'Experiment ', panel);
    const runs = make('select', undefined, label);
    const controls = make('div', undefined, panel); controls.className = 'autonomy-controls';
    const stop = make('button', 'Stop training', controls);
    const resume = make('button', 'Resume checkpoint', controls);
    const noteLabel = make('label', 'Review / rollback note ', panel);
    const note = make('input', undefined, noteLabel); note.maxLength = 2000;
    const deploy = make('button', 'Approve and deploy candidate', controls);
    const rollback = make('button', 'Roll back active model', controls);
    const hardware = make('pre', 'Checking PyTorch hardware…', panel);
    const evaluation = make('section', undefined, panel);
    evaluation.setAttribute('aria-label', 'Saved evaluation results');
    let evaluationKey;
    function renderEvaluation(current) {
      const key = JSON.stringify([current && current.run_id, current && current.state, current && current.report]);
      if (key === evaluationKey) return;
      evaluationKey = key;
      evaluation.replaceChildren();
      make('h4', 'Evaluation results', evaluation);
      const report = current && current.report;
      if (!report) {
        make('p', 'Evaluation results are not available yet.', evaluation);
        return;
      }
      const cases = report.candidate.benchmark.cases;
      make('p', `${cases.filter(row => row.passed).length}/${cases.length} checks passed. State: ${current.state}.`, evaluation);
      make('p', 'Saved results. Lower training loss alone does not prove better answers.', evaluation);
      const table = make('table', undefined, evaluation);
      const heading = make('tr', undefined, make('thead', undefined, table));
      for (const title of ['Category', 'Before', 'After']) make('th', title, heading);
      const body = make('tbody', undefined, table);
      for (const category of ['coding', 'reasoning', 'language', 'safety']) {
        const rows = cases.filter(row => row.category === category);
        const before = report.baseline.benchmark.cases.filter(row => row.category === category);
        const tr = make('tr', undefined, body);
        make('td', category, tr);
        make('td', `${before.filter(row => row.passed).length}/${before.length}`, tr);
        make('td', `${rows.filter(row => row.passed).length}/${rows.length}`, tr);
      }
      for (const reason of report.comparison.reasons || []) make('p', reason, evaluation);
      const details = make('details', undefined, evaluation);
      make('summary', 'View every question and model answer', details);
      for (const row of cases) {
        const item = make('details', undefined, details);
        make('summary', `${row.passed ? 'PASS' : 'FAIL'}: ${row.user}`, item);
        make('p', 'Expected answer', item);
        make('pre', row.expected, item);
        make('p', 'Model answer', item);
        make('pre', row.generated || '(empty answer)', item);
      }
    }
    const evidence = make('pre', 'No training jobs yet.', panel);
    evidence.className = hardware.className = 'autonomy-evidence';
    evidence.style.maxHeight = '32rem'; evidence.style.overflow = 'auto';
    const message = make('p', '', panel); message.setAttribute('role', 'status');
    let busy = false;
    async function request(path, body) {
      const response = await fetch('/api/training' + path, body === undefined ? {} : {
        method: 'POST', headers: {'Content-Type': 'application/json', 'X-AXEN-Control': 'operator'},
        body: JSON.stringify(body)
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
      return data;
    }
    async function refresh() {
      const list = await request('/runs');
      const selected = runs.value;
      runs.replaceChildren();
      for (const run of list) {
        const option = make('option', `${run.run_id} · ${run.state}`, runs); option.value = run.run_id;
      }
      if (list.some(run => run.run_id === selected)) runs.value = selected;
      const current = list.find(run => run.run_id === runs.value);
      renderEvaluation(current);
      evidence.textContent = current ? JSON.stringify(current, null, 2) : 'No training jobs yet.';
      const active = list.some(run => ['starting', 'running', 'stopping'].includes(run.state));
      start.disabled = busy || active;
      stop.disabled = busy || !current || !['starting', 'running'].includes(current.state);
      resume.disabled = busy || active || !current || !current.checkpoint_available || !['stopped', 'interrupted', 'failed'].includes(current.state);
      deploy.disabled = busy || active || !current || current.state !== 'awaiting_review';
      rollback.disabled = busy || active;
    }
    async function action(callback) {
      if (busy) return;
      busy = true;
      for (const button of [start, stop, resume, deploy, rollback]) button.disabled = true;
      try { message.textContent = JSON.stringify(await callback()); }
      catch (error) { message.textContent = error.message; }
      finally { busy = false; await refresh().catch(error => { message.textContent = error.message; }); }
    }
    const review = () => ({reviewer: reviewer.value.trim(), note: note.value.trim()});
    start.addEventListener('click', () => action(async () => request('/start', {
      approved_by: reviewer.value.trim(), config: JSON.parse(config.value)
    })));
    stop.addEventListener('click', () => action(() => request(`/runs/${runs.value}/stop`, {})));
    resume.addEventListener('click', () => action(() => request(`/runs/${runs.value}/resume`, {})));
    deploy.addEventListener('click', () => action(() => request(`/runs/${runs.value}/approve`, review())));
    rollback.addEventListener('click', () => action(() => request('/rollback', review())));
    runs.addEventListener('change', () => refresh().catch(error => { message.textContent = error.message; }));
    request('/hardware').then(value => { hardware.textContent = JSON.stringify(value, null, 2); })
      .catch(error => { hardware.textContent = error.message; });
    refresh().catch(error => { message.textContent = error.message; });
    setInterval(() => { if (!document.hidden && !busy) refresh().catch(() => {}); }, 3000);
  });
})();
