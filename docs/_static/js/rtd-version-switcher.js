(() => {
  const channelSlugs = new Set(["latest", "stable", "prerelease"]);

  function displayVersion(value) {
    return String(value || "").replace(/^spectrochempy-v(?=\d)/, "");
  }

  function documentationURL(version) {
    try {
      const url = new URL(version.urls.documentation);
      return ["https:", "http:"].includes(url.protocol) ? url.href : null;
    } catch {
      return null;
    }
  }

  function populate(data, localPreview = false) {
    const versions = data?.versions;
    if (!versions?.current || !Array.isArray(versions.active)) return;
    const available = versions.active.filter(
      (version) => version.built && !version.hidden && documentationURL(version) &&
        (localPreview || version.slug !== versions.current.slug),
    );
    let populated = false;
    document.querySelectorAll(".scp-version-switcher").forEach((container) => {
      const select = container.querySelector("select");
      const current = versions.current;
      const buildVersion = displayVersion(
        container.dataset.buildVersion || container.dataset.buildLabel,
      );
      const label = localPreview
        ? container.dataset.buildLabel
        : current.type === "external"
          ? `PR #${current.slug} · ${buildVersion}`
          : channelSlugs.has(current.slug)
            ? `${buildVersion} · ${current.slug}`
            : displayVersion(container.dataset.buildLabel);
      select.title = localPreview
        ? "Documentation version — local preview"
        : `Documentation version — ${current.slug}`;
      select.replaceChildren(new Option(label, "", true, true));
      available.forEach((version) => {
        const name = displayVersion(version.display_name || (
          ["latest", "stable"].includes(version.slug)
            ? version.slug
            : version.verbose_name || version.slug
        ));
        const option = new Option(name, documentationURL(version));
        option.title = version.slug;
        select.add(option);
      });
      select.disabled = available.length === 0;
      select.onchange = available.length ? () => {
        if (select.value) window.location.assign(select.value);
      } : null;
      if (available.length) populated = true;
    });
    if (!localPreview) {
      if (populated) document.documentElement.classList.add("scp-version-switcher-ready");
      else document.documentElement.classList.remove("scp-version-switcher-ready");
    }
  }

  document.addEventListener("readthedocs-addons-data-ready", (event) => {
    populate(event.detail.data());
  });

  if (globalThis.ReadTheDocsEventData) {
    populate(globalThis.ReadTheDocsEventData.data());
  }

  const preview = document.querySelector(".scp-version-switcher[data-preview-json]");
  if (preview) {
    fetch(preview.dataset.previewJson)
      .then((response) => {
        if (!response.ok) throw new Error("Version preview unavailable");
        return response.json();
      })
      .then((data) => populate(data, true))
      .catch(() => {});
  }
})();
