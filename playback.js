/** Play one throw using sensor time. Slow redraws skip ahead instead of queuing. */
function enablePlayback(plot) {
  const slider = plot.layout.sliders?.[0];
  if (!slider) return;
  const steps = slider.steps;
  let run = 0;

  // Manual scrubbing takes control of the marker immediately.
  plot.on("plotly_sliderchange", event => {
    if (event.interaction) run++;
  });
  plot.stopPlayback = () => { run++; };
  plot.on("plotly_buttonclicked", event => {
    if (event.button.label !== "▶ Play") return;
    const current = ++run;
    const start = performance.now();
    let index = 0;

    async function advance() {
      if (run !== current || !plot.data || !plot.offsetWidth) return;
      const step = steps[index];
      await Plotly.update(plot, step.args[0], {"sliders[0].active": index}, step.args[1]);
      if (index === steps.length - 1) return;
      requestAnimationFrame(waitForSample);
    }

    function waitForSample(now) {
      if (run !== current || !plot.data || !plot.offsetWidth) return;
      const time = Number(steps[0].value) + (now - start) / 1000;
      if (Number(steps[index + 1].value) > time) {
        requestAnimationFrame(waitForSample);
        return;
      }
      while (index + 1 < steps.length && Number(steps[index + 1].value) <= time) index++;
      advance();
    }
    advance();
  });
}
