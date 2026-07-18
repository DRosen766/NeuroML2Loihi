// Lock the docs to the light theme (dark mode disabled).
// Furo derives its theme from the `data-theme` attribute on <body> and the
// "theme" localStorage key. We pin both to "light" so the page never renders
// dark, regardless of the visitor's OS colour-scheme preference. The toggle
// control itself is hidden via force-light.css.
(function () {
  try {
    localStorage.setItem("theme", "light");
  } catch (e) {
    /* localStorage may be unavailable (private mode); ignore. */
  }
  function forceLight() {
    document.documentElement.dataset.theme = "light";
    if (document.body) {
      document.body.dataset.theme = "light";
    }
  }
  forceLight();
  document.addEventListener("DOMContentLoaded", forceLight);
})();
