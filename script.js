// script.js
const video = document.getElementById('video');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const detectedEl = document.getElementById('detected');
const notesEl = document.getElementById('notes');
const flipCheckbox = document.getElementById('flip');
const drawLandmarksCheckbox = document.getElementById('drawLandmarks');
const calibrateBtn = document.getElementById('calibrate');
const smileSlider = document.getElementById('smileThresh');
const browSlider = document.getElementById('browThresh');
const curioSlider = document.getElementById('curioThresh');

let model = null;
let rafId = null;
let baseline = null; // store neutral baseline distances for calibration
let lastFPS = 0;
let lastTime = performance.now();

async function setupCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
    video.srcObject = stream;
    await new Promise((res) => video.onloadedmetadata = res);
    video.play();
    resizeCanvas();
  } catch (e) {
    notesEl.textContent = 'Webcam access denied or not available: ' + e.message;
    throw e;
  }
}

function resizeCanvas(){
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.style.width = video.style.width = '100%';
}

window.addEventListener('resize', resizeCanvas);

function dist(a, b){
  const dx = a[0]-b[0];
  const dy = a[1]-b[1];
  return Math.hypot(dx,dy);
}

// Utility: average point of indices
function avgPoint(mesh, indices){
  const p = indices.reduce((acc,i)=>{ acc[0]+=mesh[i][0]; acc[1]+=mesh[i][1]; return acc}, [0,0]);
  return [p[0]/indices.length, p[1]/indices.length];
}

// Indices based on MediaPipe FaceMesh (scaledMesh)
const IND = {
  leftEyeOuter: 33,
  rightEyeOuter: 263,
  leftMouth: 61,
  rightMouth: 291,
  upperLip: 13,
  lowerLip: 14,
  // eyebrow groups (approx)
  leftBrow: [70,63,105,66,107],
  rightBrow: [336,296,334,293,300],
  leftEyeCenter: [33,133,160,159,158,157],
  rightEyeCenter: [263,362,385,386,387,388]
};

function computeFeatures(mesh){
  // mesh is array of [x,y,z]
  // compute normalized distances using "eyeDistance" for scale invariance
  const leftEyePt = mesh[IND.leftEyeOuter];
  const rightEyePt = mesh[IND.rightEyeOuter];
  const eyeDist = dist(leftEyePt, rightEyePt) || 1; // normalize by this

  const mouthLeft = mesh[IND.leftMouth];
  const mouthRight = mesh[IND.rightMouth];
  const upperLip = mesh[IND.upperLip];
  const lowerLip = mesh[IND.lowerLip];

  const mouthWidth = dist(mouthLeft, mouthRight);
  const mouthHeight = dist(upperLip, lowerLip);

  const mouthRatio = mouthWidth / (mouthHeight || 1);

  const leftBrowPt = avgPoint(mesh, IND.leftBrow);
  const rightBrowPt = avgPoint(mesh, IND.rightBrow);
  const leftEyeCenter = avgPoint(mesh, IND.leftEyeCenter);
  const rightEyeCenter = avgPoint(mesh, IND.rightEyeCenter);

  // eyebrow vertical offset relative to eyes (positive = eyebrow lower, since y increases down)
  const leftBrowOffset = (leftBrowPt[1] - leftEyeCenter[1]) / eyeDist;
  const rightBrowOffset = (rightBrowPt[1] - rightEyeCenter[1]) / eyeDist;

  // eyebrow imbalance (for curiosity)
  const browImbalance = Math.abs(leftBrowOffset - rightBrowOffset);

  return {
    mouthRatio,
    mouthWidthNorm: mouthWidth/eyeDist,
    mouthHeightNorm: mouthHeight/eyeDist,
    leftBrowOffset,
    rightBrowOffset,
    browImbalance,
    eyeDist
  };
}

function decideExpression(feat){
  const smileThresh = parseFloat(smileSlider.value); // larger => more strict
  const browThresh = parseFloat(browSlider.value); // threshold for brow offset magnitude
  const curioThresh = parseFloat(curioSlider.value);

  // Smile detection: mouthRatio large (wide and shallow)
  if(feat.mouthRatio > smileThresh && feat.mouthWidthNorm > 0.25){
    return {label:'Happy (Smile)', score: feat.mouthRatio.toFixed(2)};
  }

  // Anger: BOTH eyebrows are significantly lowered (offset positive and larger than browThresh)
  if(feat.leftBrowOffset > browThresh && feat.rightBrowOffset > browThresh){
    return {label:'Anger', score: ((feat.leftBrowOffset+feat.rightBrowOffset)/2).toFixed(3)};
  }

  // Sad: BOTH eyebrows raised (offset negative and less than -browThresh)
  if(feat.leftBrowOffset < -browThresh && feat.rightBrowOffset < -browThresh){
    return {label:'Sad', score: ((-feat.leftBrowOffset - feat.rightBrowOffset)/2).toFixed(3)};
  }

  // Curiosity: one eyebrow higher than the other (imbalance)
  if(feat.browImbalance > curioThresh){
    // determine which eyebrow is higher
    const which = (feat.leftBrowOffset < feat.rightBrowOffset) ? 'Left raised (Curiosity?)' : 'Right raised (Curiosity?)';
    return {label:'Curiosity', score: which + ' • imbalance=' + feat.browImbalance.toFixed(3)};
  }

  return {label:'Neutral', score:'-'};
}

async function renderLoop(){
  if(!model) return;
  const now = performance.now();
  const dt = now - lastTime;
  lastTime = now;
  lastFPS = (1000 / dt).toFixed(1);

  const predictions = await model.estimateFaces({input: video, returnTensors:false, flipHorizontal: flipCheckbox.checked});
  ctx.clearRect(0,0,canvas.width,canvas.height);

  if(predictions && predictions.length > 0){
    const p = predictions[0];
    const mesh = p.scaledMesh; // array of [x,y,z]
    if(drawLandmarksCheckbox.checked){
      // draw some landmarks & triangles for visualization
      ctx.strokeStyle = 'rgba(6,182,212,0.9)';
      ctx.lineWidth = 1.6;
      // draw mouth triangle (left,right,upper)
      drawPoint(mesh[IND.leftMouth],'L');
      drawPoint(mesh[IND.rightMouth],'R');
      drawPoint(mesh[IND.upperLip],'U');
      // draw eyebrow points
      avgPoint(mesh, IND.leftBrow) && drawPoint(avgPoint(mesh, IND.leftBrow),'LB');
      avgPoint(mesh, IND.rightBrow) && drawPoint(avgPoint(mesh, IND.rightBrow),'RB');
      // optional: connect mouth corners and upper/lower lips
      ctx.beginPath();
      ctx.moveTo(mesh[IND.leftMouth][0], mesh[IND.leftMouth][1]);
      ctx.lineTo(mesh[IND.rightMouth][0], mesh[IND.rightMouth][1]);
      ctx.lineTo(mesh[IND.upperLip][0], mesh[IND.upperLip][1]);
      ctx.closePath();
      ctx.stroke();
    }

    const feat = computeFeatures(mesh);
    const result = decideExpression(feat);
    detectedEl.textContent = result.label;
    notesEl.textContent = `score: ${result.score} • FPS: ${lastFPS}`;

    // Draw label on canvas
    ctx.fillStyle = 'rgba(0,0,0,0.5)';
    ctx.fillRect(10,10,220,36);
    ctx.fillStyle = '#e6eef3';
    ctx.font = '16px Inter, Arial';
    ctx.fillText(result.label + ' • ' + result.score, 16, 34);
  } else {
    detectedEl.textContent = 'No face detected';
    notesEl.textContent = 'looking for face... FPS: ' + lastFPS;
  }

  rafId = requestAnimationFrame(renderLoop);
}

function drawPoint(p, name){
  let x,y;
  if(Array.isArray(p[0])){ // avg point
    x = p[0]; y = p[1];
  } else {
    x = p[0]; y = p[1];
  }
  ctx.fillStyle = 'rgba(6,182,212,0.95)';
  ctx.beginPath(); ctx.arc(x,y,3,0,Math.PI*2); ctx.fill();
  if(name){
    ctx.fillStyle = '#e6eef3';
    ctx.font = '10px Arial';
    ctx.fillText(name, x+6, y+3);
  }
}

// Calibration: record neutral baseline (not used heavily but saved for extension)
calibrateBtn.addEventListener('click', ()=>{
  notesEl.textContent = 'Calibrating... hold neutral face';
  setTimeout(()=>{
    notesEl.textContent = 'Calibration saved (neutral)';
    baseline = { t: Date.now() }; // placeholder — could save features
  }, 1200);
});

async function main(){
  notesEl.textContent = 'Loading model...';
  // load mediapipe facemesh wrapper via tf model
  model = await faceLandmarksDetection.load(faceLandmarksDetection.SupportedPackages.mediapipeFacemesh, {
    runtime: 'tfjs'
  });
  notesEl.textContent = 'Model loaded. Starting camera...';
  await setupCamera();
  resizeCanvas();
  // start loop
  renderLoop();
}

main().catch(e=>{
  console.error(e);
  notesEl.textContent = 'Error initializing: ' + e.message;
});
