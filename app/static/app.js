const $ = s => document.querySelector(s);
const SR = 8000;
let ctx, proc, src, stream, chunks = [], recording = false;

function resample(x, from, to) {            // box-filter downsample (anti-aliasing بسيط)
  const r = from / to, n = Math.floor(x.length / r), y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * r), b = Math.max(a + 1, Math.floor((i + 1) * r));
    let s = 0; for (let j = a; j < b; j++) s += x[j]; y[i] = s / (b - a);
  }
  return y;
}
function encodeWav(x, sr) {
  const buf = new ArrayBuffer(44 + x.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, 'RIFF'); v.setUint32(4, 36 + x.length * 2, true); w(8, 'WAVEfmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, 'data'); v.setUint32(40, x.length * 2, true);
  x.forEach((s, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 0x7fff, true));
  return new Blob([buf], {type: 'audio/wav'});
}
async function startRec() {
  try { stream = await navigator.mediaDevices.getUserMedia({audio: true}); }
  catch { $('#msg').textContent = 'مش قادر أوصل للميكروفون. لازم تفتح الموقع من localhost أو https وتدي الإذن.'; return; }
  ctx = new AudioContext(); src = ctx.createMediaStreamSource(stream); proc = ctx.createScriptProcessor(4096, 1, 1);
  chunks = []; proc.onaudioprocess = e => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  src.connect(proc); proc.connect(ctx.destination);
  recording = true; $('#rec').textContent = '⏹️ إيقاف'; $('#rec').classList.add('rec'); $('#msg').textContent = 'بسجّل...';
}
function stopRec() {
  proc.disconnect(); src.disconnect(); stream.getTracks().forEach(t => t.stop());
  const rate = ctx.sampleRate; ctx.close(); recording = false;
  $('#rec').textContent = '🎙️ ابدأ التسجيل'; $('#rec').classList.remove('rec');
  const all = new Float32Array(chunks.reduce((a, c) => a + c.length, 0)); let o = 0;
  chunks.forEach(c => { all.set(c, o); o += c.length; });
  send(encodeWav(resample(all, rate, SR), SR));
}
$('#rec').onclick = () => recording ? stopRec() : startRec();
$('#file').onchange = e => e.target.files[0] && send(e.target.files[0]);

async function send(blob) {
  $('#msg').textContent = 'جاري التعرف...';
  const fd = new FormData(); fd.append('audio', blob, 'a.wav');
  const r = await fetch('/api/transcribe', {method: 'POST', body: fd}), j = await r.json();
  if (!r.ok) { $('#msg').textContent = j.error; return; }
  $('#msg').textContent = ''; $('#text').textContent = j.text || 'مفيش كلام اتسمع';
  draw(j);
  const tb = $('#segs tbody'); tb.innerHTML = '';
  j.segments.forEach(s => { const tr = tb.insertRow();
    [s.digit, s.start.toFixed(2) + ' s', s.end.toFixed(2) + ' s', s.confidence == null ? '–' : Math.round(s.confidence * 100) + '%']
      .forEach(v => tr.insertCell().textContent = v); });
  $('#segs').hidden = !j.segments.length;
}
function draw(j) {
  const c = $('#wave'), g = c.getContext('2d'), W = c.width, H = c.height, css = getComputedStyle(document.body);
  g.clearRect(0, 0, W, H);
  g.fillStyle = 'rgba(11,107,87,.18)';
  j.segments.forEach(s => g.fillRect(s.start / j.duration * W, 0, (s.end - s.start) / j.duration * W, H));
  g.strokeStyle = css.getPropertyValue('--brand'); g.lineWidth = 2; g.beginPath();
  j.peaks.forEach((p, i) => { const x = i / j.peaks.length * W; g.moveTo(x, H / 2 - p * H / 2); g.lineTo(x, H / 2 + p * H / 2); });
  g.stroke();
  g.fillStyle = css.getPropertyValue('--ink'); g.font = '18px sans-serif';
  j.segments.forEach(s => g.fillText(s.digit, s.start / j.duration * W + 4, 18));
}
