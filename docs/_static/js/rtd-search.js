(() => {
  let enabled = false;
  let config;
  const configured = new WeakMap();

  function configureSearch() {
    const search = document.querySelector("readthedocs-search");
    const registry = document.getElementById("scp-search-projects");
    if (!enabled || !search || !registry || configured.get(search) === config) return;
    if (typeof search.loadConfig !== "function") return;
    const project = config.projects?.current?.slug;
    const version = config.versions?.current?.slug;
    if (!project || !version) return;
    try {
      const filters = [["Core", `project:${project}/${version}`, false]];
      for (const plugin of JSON.parse(registry.textContent)) {
        const target = plugin.versions?.[version];
        if (target && plugin.project !== project) {
          filters.push([plugin.label, `project:${plugin.project}/${target}`, false]);
        }
      }
      if (filters.length > 1) {
        search.loadConfig({
          ...config,
          addons: {
            ...config.addons,
            search: {
              ...config.addons.search,
              default_filter: filters.map((filter) => filter[1]).join(" "),
              filters,
            },
          },
        });
      }
      configured.set(search, config);
    } catch {
      return;
    }
  }

  document.addEventListener("readthedocs-addons-data-ready", (event) => {
    config = event.detail.data();
    enabled = config?.addons?.search?.enabled === true;
    configureSearch();
  });

  if (globalThis.ReadTheDocsEventData) {
    config = globalThis.ReadTheDocsEventData.data();
    enabled = config?.addons?.search?.enabled === true;
    configureSearch();
  }

  document.addEventListener("readthedocs-search-show", configureSearch, true);

  function openSearch(event) {
    if (!enabled || !document.querySelector("readthedocs-search")) return;
    configureSearch();
    event.preventDefault();
    event.stopImmediatePropagation();
    document.dispatchEvent(new CustomEvent("readthedocs-search-show"));
  }

  document.addEventListener("click", (event) => {
    if (event.target.closest(".search-button__button")) openSearch(event);
  }, true);

  document.addEventListener("focusin", (event) => {
    if (event.target.matches(".bd-search input")) openSearch(event);
  }, true);

  window.addEventListener("keydown", (event) => {
    if (!event.shiftKey && !event.altKey &&
        (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      openSearch(event);
    }
  }, true);
})();
