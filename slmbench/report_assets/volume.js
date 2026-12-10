const volumeInput = document.getElementById("requests");
volumeInput.addEventListener("input", () => {
  const valid = volumeInput.validity.valid;
  volumeInput.setAttribute("aria-invalid", String(!valid));
  for (const output of document.querySelectorAll("output[data-rate]")) {
    if (!valid) {
      output.value = "Enter a whole number";
      continue;
    }
    const dollars = Number(output.dataset.rate) * volumeInput.valueAsNumber / 1000;
    const digits = dollars === 0 ? 0 : dollars < 1 ? Math.max(2, 2 - Math.floor(Math.log10(dollars))) : dollars < 100 ? 2 : 0;
    output.value = "$" + dollars.toLocaleString("en-US", {
      minimumFractionDigits: dollars >= 1 ? digits : 0,
      maximumFractionDigits: Math.min(digits, 20)
    });
  }
});
