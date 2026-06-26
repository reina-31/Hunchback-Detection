const title = document.querySelector("#title");
const message = document.querySelector("#message");
const adjustedBtn = document.querySelector("#adjustedBtn");
const pauseBtn = document.querySelector("#pauseBtn");

window.desktopAlert?.onAlertData((payload) => {
  title.textContent = payload?.title || "坐姿提醒";
  message.textContent =
    payload?.body || "你的头部好像保持前倾或低头一会儿了。稍微坐直，并让头部回到舒适位置吧。";
});

adjustedBtn.addEventListener("click", () => {
  window.desktopAlert?.sendAction("adjusted");
});

pauseBtn.addEventListener("click", () => {
  window.desktopAlert?.sendAction("pause");
});
