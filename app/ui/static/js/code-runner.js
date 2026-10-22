(function (global) {
  'use strict';
  const PYTHON = ['python', 'py', 'python3'];
  const PREVIEW = ['html', 'htm', 'css', 'javascript', 'js'];
  async function run(button) {
    const block = button.closest('.code-block-container');
    if (!block || button.disabled) return;
    const language = (button.dataset.language || '').trim().toLowerCase();
    const code = block.querySelector('.code-block-content').textContent;
    const previous = block.querySelector('.code-output');
    const stdin = previous?.querySelector('textarea')?.value || '';
    if (previous?.cleanup) previous.cleanup();
    previous?.remove();
    const output = document.createElement('section');
    output.className = 'code-output';
    output.setAttribute('aria-live', 'polite');
    output.setAttribute('aria-busy', 'true');
    const heading = document.createElement('div');
    heading.className = 'code-output-heading';
    const label = document.createElement('span');
    label.textContent = 'Running code...';
    const close = document.createElement('button');
    close.className = 'code-copy-btn';
    close.type = 'button';
    close.textContent = 'Close';
    heading.append(label, close);
    const text = document.createElement('pre');
    text.textContent = 'Running code...';
    output.append(heading, text);
    block.appendChild(output);
    const buttonLabel = button.querySelector('span');
    const originalLabel = buttonLabel?.textContent;
    button.disabled = true;
    if (buttonLabel) buttonLabel.textContent = 'Running...';
    let disposed = false;
    let timer;
    let removeListener = () => {};
    const controller = new AbortController();
    const finish = (status) => {
      if (disposed) return;
      label.textContent = status;
      output.setAttribute('aria-busy', 'false');
      button.disabled = false;
      if (buttonLabel) buttonLabel.textContent = originalLabel;
    };
    output.cleanup = () => {
      disposed = true;
      clearTimeout(timer);
      controller.abort();
      removeListener();
      output.querySelector('iframe')?.remove();
      button.disabled = false;
      if (buttonLabel) buttonLabel.textContent = originalLabel;
    };
    // Closing a Python result only dismisses the view; the bounded server run
    // may continue until its five-second limit. Do not imply server cancellation.
    close.onclick = () => { output.cleanup(); output.remove(); };
    try {
      if (PYTHON.includes(language)) {
        const inputLabel = document.createElement('label');
        inputLabel.className = 'code-input-label';
        inputLabel.textContent = 'Program input (optional, one value per line)';
        const input = document.createElement('textarea');
        input.className = 'code-stdin';
        input.setAttribute('aria-label', 'Program input');
        input.placeholder = 'For input() programs, enter values here and click Run again.';
        input.value = stdin;
        input.rows = 2;
        inputLabel.appendChild(input);
        const rerun = document.createElement('button');
        rerun.type = 'button';
        rerun.className = 'code-copy-btn';
        rerun.textContent = 'Run again';
        rerun.onclick = () => run(button);
        output.append(inputLabel, rerun);
        timer = setTimeout(() => controller.abort(), 15000);
        const response = await fetch('/api/code/run', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          signal: controller.signal,
          body: JSON.stringify({code, language, stdin: stdin ? stdin.replace(/\n?$/, '\n') : ''})
        });
        const contentType = response.headers.get('content-type') || '';
        if (!contentType.includes('application/json')) {
          throw new Error('Code runner is unavailable. Restart AXEN and refresh this page.');
        }
        const result = await response.json();
        if (!response.ok) {
          throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not run code (' + response.status + ')');
        }
        if (disposed) return;
        finish(result.timeout ? 'Output - Timed out' : result.success ? 'Output - Completed' : 'Output - Error');
        text.textContent = [result.stdout, result.stderr, result.error].filter(Boolean).join('\n\n')
          || 'Execution finished without printed output. Add print(...) or call your function to display a result.';
        if ((result.stderr || '').includes('EOFError')) {
          text.textContent += '\n\nThis program needs input. Enter the values below, then click Run again.';
        }
      } else if (PREVIEW.includes(language)) {
        text.textContent = '';
        const frame = document.createElement('iframe');
        frame.title = 'Generated code output';
        frame.setAttribute('sandbox', 'allow-scripts');
        frame.setAttribute('referrerpolicy', 'no-referrer');
        const token = global.crypto.randomUUID();
        const receive = event => {
          if (disposed || event.source !== frame.contentWindow || event.data?.token !== token) return;
          if (event.data.kind === 'ready') {
            finish('Output - Preview ready');
            if (!text.textContent) text.textContent = 'Preview loaded. Console output appears here.';
          } else {
            if (text.textContent === 'Preview loaded. Console output appears here.') text.textContent = '';
            text.textContent = (text.textContent + String(event.data.text).slice(0, 4000) + '\n').slice(-20000);
            if (event.data.kind === 'error') finish('Output - Error');
          }
        };
        global.addEventListener('message', receive);
        removeListener = () => global.removeEventListener('message', receive);
        const bridge = `<script>(()=>{const send=(kind,text)=>parent.postMessage({token:${JSON.stringify(token)},kind,text},'*'); const show=x=>{try{return typeof x==='string'?x:JSON.stringify(x)??String(x)}catch{return String(x)}}; for(const name of ['log','info','warn','error']) console[name]=(...args)=>send(name==='error'?'error':'log',args.map(show).join(' ')); let failed=false; window.addEventListener('error',e=>{failed=true;send('error',e.message)}); window.addEventListener('unhandledrejection',e=>{failed=true;send('error',String(e.reason))}); window.addEventListener('load',()=>{if(!failed)send('ready','')});})();<\/script>`;
        const policy = '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'unsafe-inline\'; style-src \'unsafe-inline\'; img-src data: blob:; connect-src \'none\'; form-action \'none\';">';
        let content = code;
        if (['javascript', 'js'].includes(language)) content = `<script>${code.replace(/<\/script/gi, '<\\/script')}<\/script>`;
        if (language === 'css') content = `<style>${code.replace(/<\/style/gi, '<\\/style')}</style><h1>CSS preview</h1><p>Sample paragraph</p><button>Sample button</button>`;
        frame.srcdoc = policy + bridge + content;
        output.insertBefore(frame, text);
        // Let the frame report load/runtime errors before marking it complete.
        return;
      } else {
        text.textContent = `Running ${language} is not supported here. Use Python, HTML, CSS, or JavaScript.`;
        finish('Output - Runtime unavailable');
      }
    } catch (error) {
      if (!disposed) {
        finish('Output - Error');
        text.textContent = error.name === 'AbortError'
          ? 'The code runner did not respond in time. Restart AXEN and try again.'
          : error.message;
      }
    } finally {
      clearTimeout(timer);
      if (!PREVIEW.includes(language) && !disposed) {
        output.setAttribute('aria-busy', 'false');
        button.disabled = false;
        if (buttonLabel) buttonLabel.textContent = originalLabel;
      }
    }
  }
  global.AxenCodeRunner = {run};
})(window);
