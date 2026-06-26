import {
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";

const video = document.querySelector("#video");
const canvas = document.querySelector("#overlay");
const ctx = canvas.getContext("2d");
const statusPill = document.querySelector("#statusPill");
const alertBox = document.querySelector("#alertBox");
const calibrateBtn = document.querySelector("#calibrateBtn");
const notificationBtn = document.querySelector("#notificationBtn");
const notificationText = document.querySelector("#notificationText");
const adjustedBtn = document.querySelector("#adjustedBtn");
const pauseBtn = document.querySelector("#pauseBtn");
const calibrationProgress = document.querySelector("#calibrationProgress span");
const calibrationText = document.querySelector("#calibrationText");

const eyeDropValue = document.querySelector("#eyeDropValue");
const faceScaleValue = document.querySelector("#faceScaleValue");
const pitchValue = document.querySelector("#pitchValue");
const yawValue = document.querySelector("#yawValue");

const eyeDropThreshold = document.querySelector("#eyeDropThreshold");
const faceScaleThreshold = document.querySelector("#faceScaleThreshold");
const pitchThreshold = document.querySelector("#pitchThreshold");
const holdSeconds = document.querySelector("#holdSeconds");
const invertPitch = document.querySelector("#invertPitch");

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";

const CALIBRATION_MS = 8000;
const RECENT_WINDOW_MS = 1000;
const RECOVERY_MS = 4000;
const COOLDOWN_MS = 120000;
const PAUSE_MS = 600000;
const YAW_PAUSE_DEGREES = 15;
const LANDMARK_CONFIDENCE_MIN = 0.52;
const EYE_LEFT = [33, 133];
const EYE_RIGHT = [362, 263];
const FACE_WIDTH_POINTS = [127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356];
const FACE_HEIGHT_POINTS = [10, 151, 9, 8, 168, 197, 5, 4, 75, 94, 2, 164, 11, 12, 15, 16, 17, 18, 200, 199, 175, 152];

let faceLandmarker;
let drawingUtils;
let baseline = null;
let recentSamples = [];
let calibrationSamples = [];
let calibrationStart = 0;
let badSince = null;
let normalSince = null;
let cooldownUntil = 0;
let pausedUntil = 0;
let alertActive = false;
let cameraChangePrompted = false;
let desktopNotification = null;

function median(values) {
  const sorted = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!sorted.length) return NaN;
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function medianSample(samples) {
  return {
    eyeCenterY: median(samples.map((sample) => sample.eyeCenterY)),
    faceWidth: median(samples.map((sample) => sample.faceWidth)),
    faceHeight: median(samples.map((sample) => sample.faceHeight)),
    pitch: median(samples.map((sample) => sample.pitch)),
    yaw: median(samples.map((sample) => sample.yaw)),
  };
}

function setStatus(text, tone = "") {
  statusPill.textContent = text;
  statusPill.className = `status-pill ${tone}`.trim();
}

function resizeCanvas() {
  const width = video.videoWidth || canvas.clientWidth;
  const height = video.videoHeight || canvas.clientHeight;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function distanceX(landmarks, indexes) {
  const xs = indexes.map((index) => landmarks[index].x);
  return Math.max(...xs) - Math.min(...xs);
}

function distanceY(landmarks, indexes) {
  const ys = indexes.map((index) => landmarks[index].y);
  return Math.max(...ys) - Math.min(...ys);
}

function getEyeCenterY(landmarks) {
  return median([...EYE_LEFT, ...EYE_RIGHT].map((index) => landmarks[index].y));
}

function getEulerFromMatrix(matrix) {
  const data = matrix?.data;
  if (!data || data.length < 16) {
    return { pitch: NaN, yaw: NaN, roll: NaN };
  }

  const r00 = data[0];
  const r01 = data[1];
  const r02 = data[2];
  const r10 = data[4];
  const r11 = data[5];
  const r12 = data[6];
  const r20 = data[8];
  const r21 = data[9];
  const r22 = data[10];
  const sy = Math.hypot(r00, r10);
  const singular = sy < 1e-6;
  const x = singular ? Math.atan2(-r12, r11) : Math.atan2(r21, r22);
  const y = singular ? Math.atan2(-r20, sy) : Math.atan2(-r20, sy);
  const z = singular ? 0 : Math.atan2(r10, r00);

  return {
    pitch: (x * 180) / Math.PI,
    yaw: (y * 180) / Math.PI,
    roll: (z * 180) / Math.PI,
  };
}

function sampleFromResult(result) {
  const landmarks = result.faceLandmarks?.[0];
  if (!landmarks) return null;

  const faceWidth = distanceX(landmarks, FACE_WIDTH_POINTS);
  const faceHeight = distanceY(landmarks, FACE_HEIGHT_POINTS);
  const eyeCenterY = getEyeCenterY(landmarks);
  const transform = result.facialTransformationMatrixes?.[0];
  const euler = getEulerFromMatrix(transform);

  if (
    faceWidth < LANDMARK_CONFIDENCE_MIN / 10 ||
    faceHeight < LANDMARK_CONFIDENCE_MIN / 10 ||
    !Number.isFinite(eyeCenterY)
  ) {
    return null;
  }

  return {
    eyeCenterY,
    faceWidth,
    faceHeight,
    pitch: euler.pitch,
    yaw: euler.yaw,
    landmarks,
  };
}

function drawLandmarks(landmarks) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarks || !drawingUtils) return;
  drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_TESSELATION, {
    color: "rgba(73, 205, 162, 0.22)",
    lineWidth: 1,
  });
  drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, {
    color: "rgba(255, 255, 255, 0.9)",
    lineWidth: 2,
  });
  drawingUtils.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, {
    color: "rgba(255, 255, 255, 0.9)",
    lineWidth: 2,
  });
}

function updateMetricText(metrics) {
  eyeDropValue.textContent = Number.isFinite(metrics.eyeDrop)
    ? `${(metrics.eyeDrop * 100).toFixed(1)}%`
    : "--";
  faceScaleValue.textContent = Number.isFinite(metrics.faceScale)
    ? `${metrics.faceScale.toFixed(2)}x`
    : "--";
  pitchValue.textContent = Number.isFinite(metrics.pitchDownDelta)
    ? `${metrics.pitchDownDelta.toFixed(1)}°`
    : "--";
  yawValue.textContent = Number.isFinite(metrics.yawDelta)
    ? `${metrics.yawDelta.toFixed(1)}°`
    : "--";
}

function getMetrics(sample) {
  const rawPitchDelta = sample.pitch - baseline.pitch;
  const pitchDownDelta = invertPitch.checked ? -rawPitchDelta : rawPitchDelta;
  const yawDelta = sample.yaw - baseline.yaw;
  return {
    eyeDrop: (sample.eyeCenterY - baseline.eyeCenterY) / baseline.faceHeight,
    faceScale: sample.faceWidth / baseline.faceWidth,
    pitchDownDelta,
    yawDelta,
  };
}

function getRules(metrics) {
  const badFlags = [
    metrics.eyeDrop > Number(eyeDropThreshold.value),
    metrics.faceScale > Number(faceScaleThreshold.value),
    metrics.pitchDownDelta > Number(pitchThreshold.value),
  ];
  return {
    badFlags,
    postureBad: badFlags.filter(Boolean).length >= 2,
    yawTooLarge: Math.abs(metrics.yawDelta) > YAW_PAUSE_DEGREES,
  };
}

function maybeDetectCameraChange(metrics, now) {
  if (cameraChangePrompted || !baseline || recentSamples.length < 8) return false;
  const oldest = recentSamples[0];
  const newest = recentSamples[recentSamples.length - 1];
  const interval = newest.time - oldest.time;
  if (interval > 1300 || interval < 700) return false;

  const eyeJump = Math.abs((newest.eyeCenterY - oldest.eyeCenterY) / baseline.faceHeight);
  const scaleJump = Math.abs(newest.faceWidth / oldest.faceWidth - 1);
  const stayedChanged = Math.abs(metrics.eyeDrop) > 0.18 || Math.abs(metrics.faceScale - 1) > 0.2;

  if ((eyeJump > 0.14 || scaleJump > 0.16) && stayedChanged) {
    cameraChangePrompted = true;
    cooldownUntil = now + COOLDOWN_MS;
    setStatus("摄像头或座位位置似乎发生变化，请重新校准。", "warn");
    return true;
  }
  return false;
}

function showAlert() {
  alertActive = true;
  alertBox.classList.remove("hidden");
}

function hideAlert() {
  alertActive = false;
  alertBox.classList.add("hidden");
}

function getNotificationSupportText() {
  if (window.desktopAlert?.isAvailable) {
    return "悬浮提醒已启用";
  }
  if (!("Notification" in window)) {
    return "当前浏览器不支持桌面提醒";
  }
  if (Notification.permission === "granted") {
    return "桌面提醒已启用";
  }
  if (Notification.permission === "denied") {
    return "桌面提醒已被浏览器阻止";
  }
  return "启用桌面提醒";
}

function updateNotificationButton() {
  if (!notificationBtn) return;
  notificationBtn.textContent = getNotificationSupportText();
  notificationBtn.disabled = false;
  notificationBtn.classList.toggle(
    "enabled",
    window.desktopAlert?.isAvailable || ("Notification" in window && Notification.permission === "granted")
  );
  notificationBtn.classList.toggle(
    "blocked",
    !window.desktopAlert?.isAvailable && (!("Notification" in window) || Notification.permission === "denied")
  );
}

function setNotificationText(text) {
  if (notificationText) {
    notificationText.textContent = text;
  }
}

function requestNotificationPermissionCompat() {
  if (Notification.requestPermission.length > 0) {
    return new Promise((resolve) => {
      Notification.requestPermission(resolve);
    });
  }
  return Notification.requestPermission();
}

async function requestDesktopNotificationPermission() {
  if (window.desktopAlert?.isAvailable) {
    updateNotificationButton();
    setStatus("悬浮提醒已启用", "good");
    setNotificationText("当前运行在桌面应用中，姿势异常时会显示置顶悬浮提醒。");
    showDesktopNotification("悬浮提醒已启用", "姿势异常时，这个小窗口会显示在其他应用上方。", "neck-posture-test");
    return;
  }

  notificationBtn.disabled = true;
  notificationBtn.textContent = "正在请求权限...";
  setNotificationText("已点击按钮，正在向浏览器请求桌面通知权限。");

  if (!("Notification" in window)) {
    setStatus("当前浏览器不支持桌面提醒", "warn");
    setNotificationText("当前浏览器不支持 Notification API，无法使用系统桌面通知。");
    updateNotificationButton();
    return;
  }

  if (!window.isSecureContext) {
    setStatus("通知权限需要通过 localhost 或 https 页面开启", "warn");
    setNotificationText("请用 http://localhost:8000 打开页面，不要直接双击 HTML 文件。");
    updateNotificationButton();
    return;
  }

  if (Notification.permission === "granted") {
    updateNotificationButton();
    setStatus("桌面提醒已启用", "good");
    setNotificationText("桌面提醒已经允许。已发送一条测试通知。");
    showDesktopNotification("桌面提醒已启用", "姿势异常时会在桌面右上角提醒你。", "neck-posture-test");
    return;
  }

  if (Notification.permission === "denied") {
    setStatus("桌面提醒已被浏览器阻止", "warn");
    setNotificationText("通知权限已经被拒绝。请在浏览器地址栏左侧的网站权限里把通知改为允许。");
    updateNotificationButton();
    return;
  }

  try {
    const permission = await requestNotificationPermissionCompat();
    updateNotificationButton();
    if (permission === "granted") {
      setStatus("桌面提醒已启用", "good");
      setNotificationText("桌面提醒已允许。已发送一条测试通知。");
      showDesktopNotification("桌面提醒已启用", "姿势异常时会在桌面右上角提醒你。", "neck-posture-test");
    } else {
      setStatus("桌面提醒未启用，仍会使用页面内提醒", "warn");
      setNotificationText("你没有允许通知权限。之后仍会使用页面内提醒。");
    }
  } catch (error) {
    setStatus(`桌面提醒请求失败：${error.message}`, "warn");
    setNotificationText(`通知权限请求失败：${error.message}`);
    updateNotificationButton();
  }
}

function showDesktopNotification(
  title = "坐姿提醒",
  body = "你的头部好像保持前倾或低头一会儿了。稍微坐直，并让头部回到舒适位置吧。",
  tag = "neck-posture-alert"
) {
  if (window.desktopAlert?.isAvailable) {
    window.desktopAlert.show({ title, body, tag });
    return;
  }

  if (!("Notification" in window) || Notification.permission !== "granted") {
    return;
  }

  desktopNotification?.close();
  desktopNotification = new Notification(title, {
    body,
    tag,
    renotify: true,
    requireInteraction: false,
    silent: false,
  });

  desktopNotification.onclick = () => {
    window.focus();
    desktopNotification?.close();
  };
}

function evaluatePosture(sample, now) {
  const metrics = getMetrics(sample);
  const rules = getRules(metrics);
  updateMetricText(metrics);

  if (now < pausedUntil) {
    setStatus(`已暂停，${Math.ceil((pausedUntil - now) / 60000)}分钟后恢复`, "warn");
    return;
  }

  if (maybeDetectCameraChange(metrics, now)) return;

  if (rules.yawTooLarge) {
    badSince = null;
    normalSince = null;
    setStatus("明显转头中，暂时不判断坐姿", "warn");
    return;
  }

  if (rules.postureBad) {
    normalSince = null;
    badSince ??= now;
    const seconds = Math.max(0, (now - badSince) / 1000);
    const target = Number(holdSeconds.value);
    setStatus(`姿势可能异常，已持续 ${seconds.toFixed(1)} / ${target} 秒`, "bad");
    if (!alertActive && now >= cooldownUntil && seconds >= target) {
      showAlert();
      showDesktopNotification();
      cooldownUntil = now + COOLDOWN_MS;
    }
    return;
  }

  badSince = null;
  normalSince ??= now;
  const recovered = now - normalSince >= RECOVERY_MS;
  if (recovered && alertActive) {
    hideAlert();
    window.desktopAlert?.hide();
  }
  setStatus(recovered ? "姿势正常" : "正在恢复正常", "good");
}

function handleCalibration(sample, now) {
  if (!calibrationStart) return false;
  calibrationSamples.push(sample);
  const progress = Math.min(1, (now - calibrationStart) / CALIBRATION_MS);
  calibrationProgress.style.width = `${progress * 100}%`;
  calibrationText.textContent = `校准中，请保持自然坐直：${Math.ceil((CALIBRATION_MS - (now - calibrationStart)) / 1000)}秒`;

  if (progress >= 1) {
    baseline = medianSample(calibrationSamples);
    calibrationStart = 0;
    calibrationSamples = [];
    badSince = null;
    normalSince = null;
    cameraChangePrompted = false;
    calibrateBtn.disabled = false;
    calibrateBtn.textContent = "重新校准";
    calibrationText.textContent = "校准完成。自然工作即可，明显转头时会暂停判断。";
    setStatus("校准完成，正在监测", "good");
  }
  return true;
}

async function init() {
  setStatus("正在请求摄像头权限");
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      facingMode: "user",
    },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
  resizeCanvas();

  setStatus("正在加载人脸模型");
  const filesetResolver = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
  );
  try {
    faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFacialTransformationMatrixes: true,
    });
  } catch {
    faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate: "CPU",
      },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFacialTransformationMatrixes: true,
    });
  }
  drawingUtils = new DrawingUtils(ctx);
  setStatus("请先完成8秒校准", "warn");
  requestAnimationFrame(loop);
}

function loop() {
  const now = performance.now();
  resizeCanvas();

  if (faceLandmarker && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    const result = faceLandmarker.detectForVideo(video, now);
    const rawSample = sampleFromResult(result);
    drawLandmarks(rawSample?.landmarks);

    if (!rawSample) {
      setStatus("无法判断：请保证脸部完整可见、光线充足", "warn");
      requestAnimationFrame(loop);
      return;
    }

    recentSamples.push({ ...rawSample, time: now });
    recentSamples = recentSamples.filter((sample) => now - sample.time <= RECENT_WINDOW_MS);
    const smoothSample = { ...medianSample(recentSamples), landmarks: rawSample.landmarks };

    if (!handleCalibration(smoothSample, now)) {
      if (!baseline) {
        setStatus("请先完成8秒校准", "warn");
      } else {
        evaluatePosture(smoothSample, now);
      }
    }
  }

  requestAnimationFrame(loop);
}

calibrateBtn.addEventListener("click", () => {
  calibrationStart = performance.now();
  calibrationSamples = [];
  baseline = null;
  hideAlert();
  calibrateBtn.disabled = true;
  calibrateBtn.textContent = "校准中";
  calibrationProgress.style.width = "0%";
  calibrationText.textContent = "校准中，请保持自然坐直。";
  setStatus("校准中，请保持自然坐直", "warn");
});

notificationBtn.addEventListener("click", requestDesktopNotificationPermission);

window.desktopAlert?.onAction((action) => {
  if (action === "adjusted") {
    handleAdjusted();
  }
  if (action === "pause") {
    handlePause();
  }
});

function handleAdjusted() {
  hideAlert();
  window.desktopAlert?.hide();
  desktopNotification?.close();
  cooldownUntil = performance.now() + COOLDOWN_MS;
  badSince = null;
}

function handlePause() {
  hideAlert();
  window.desktopAlert?.hide();
  desktopNotification?.close();
  pausedUntil = performance.now() + PAUSE_MS;
  badSince = null;
}

adjustedBtn.addEventListener("click", handleAdjusted);

pauseBtn.addEventListener("click", handlePause);

window.addEventListener("resize", resizeCanvas);
updateNotificationButton();

init().catch((error) => {
  console.error(error);
  setStatus(`启动失败：${error.message}`, "bad");
});
