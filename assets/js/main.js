(function () {
  "use strict";

  const state = {
    activeTableKey: "table2",
    sortColumn: null,
    sortDirection: "asc",
    search: ""
  };

  const sectionIds = [
    "home",
    "abstract",
    "method",
    "results",
    "videos",
    "download",
    "citation"
  ];
  const tableTabConfigs = [
    { id: "table-tab-2", key: "table2" },
    { id: "table-tab-3", key: "table3" },
    { id: "table-tab-4", key: "table4" },
    { id: "table-tab-ext", key: "tableExt" }
  ];

  function byId(id) {
    return document.getElementById(id);
  }

  function showToast(message) {
    const toast = byId("toast");
    if (!toast) return;
    toast.textContent = message;
    toast.classList.add("show");
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(function () {
      toast.classList.remove("show");
    }, 2600);
  }

  function toNumber(value) {
    if (typeof value !== "string") return Number(value);
    const normalized = value.replace(/[^0-9.+-]/g, "");
    const parsed = Number(normalized);
    return Number.isNaN(parsed) ? null : parsed;
  }

  function compareValues(a, b) {
    const numA = toNumber(a);
    const numB = toNumber(b);
    if (numA !== null && numB !== null) {
      return numA - numB;
    }
    return String(a).localeCompare(String(b));
  }

  function renderHero() {
    const venue = byId("paper-venue");
    const title = byId("paper-title");
    const subtitle = byId("paper-subtitle");
    const authors = byId("paper-authors");
    const affiliations = byId("paper-affiliations");
    const actions = byId("hero-actions");

    venue.textContent = SITE_META.venue + " | " + SITE_META.year;
    title.textContent = SITE_META.title;
    subtitle.textContent = SITE_META.subtitle;

    authors.innerHTML = SITE_META.authors
      .map(function (author) {
        if (author.url && author.url !== "#") {
          return '<a href="' + author.url + '" target="_blank" rel="noopener noreferrer">' + author.name + "</a>";
        }
        return "<span>" + author.name + "</span>";
      })
      .join(" | ");

    affiliations.textContent = SITE_META.affiliations.join(" | ");

    actions.innerHTML = "";
    SITE_META.buttons.forEach(function (button) {
      const anchor = document.createElement("a");
      anchor.className = "btn " + (button.type === "primary" ? "btn-primary" : "btn-secondary");
      anchor.textContent = button.label;
      anchor.href = button.href;
      if (button.target) {
        anchor.target = button.target;
        anchor.rel = "noopener noreferrer";
      }
      actions.appendChild(anchor);
    });
  }

  function renderHighlights() {
    const grid = byId("highlights-grid");
    grid.innerHTML = "";
    HIGHLIGHTS.forEach(function (item) {
      const card = document.createElement("article");
      card.className = "highlight-card";
      card.setAttribute("data-reveal", "");

      card.innerHTML =
        '<p class="highlight-metric">' + item.metric + "</p>" +
        '<p class="highlight-label">' + item.label + "</p>" +
        '<p class="highlight-detail">' + item.detail + "</p>";

      grid.appendChild(card);
    });
  }

  function renderAbstract() {
    byId("abstract-text").textContent = ABSTRACT;
    const grid = byId("contribution-grid");
    grid.innerHTML = "";
    CONTRIBUTIONS.forEach(function (entry) {
      const card = document.createElement("article");
      card.className = "contribution-card";
      card.innerHTML = "<p>" + entry + "</p>";
      grid.appendChild(card);
    });
  }

  function renderMethod() {
    const methodVisual = byId("method-visual");
    const frameworkFigure = FIGURES[0];

    if (!frameworkFigure || frameworkFigure.status !== "available") {
      methodVisual.innerHTML = '<div class="figure-placeholder">Fig.3 media unavailable</div>';
      return;
    }

    methodVisual.innerHTML =
      '<img src="' + frameworkFigure.mediaPath + '" alt="' + frameworkFigure.title + '">' +
      "<p><strong>" + frameworkFigure.id + ".</strong> " + frameworkFigure.caption + "</p>";
  }

  function resetTableState() {
    state.sortColumn = null;
    state.sortDirection = "asc";
    state.search = "";
    const searchInput = byId("table-search");
    if (searchInput) {
      searchInput.value = "";
    }
  }

  function setActiveTable(tableKey) {
    if (!TABLES[tableKey] || state.activeTableKey === tableKey) return;
    state.activeTableKey = tableKey;
    resetTableState();
    renderTableTabs();
    renderTable();
  }

  function renderTableTabs() {
    tableTabConfigs.forEach(function (config) {
      const button = byId(config.id);
      if (!button) return;
      button.classList.toggle("active", state.activeTableKey === config.key);
    });
  }

  function getActiveTable() {
    return TABLES[state.activeTableKey];
  }

  function wireTableTabs() {
    tableTabConfigs.forEach(function (config) {
      const button = byId(config.id);
      if (!button) return;
      button.addEventListener("click", function () {
        setActiveTable(config.key);
      });
    });
  }

  function applyTableFilters(rows) {
    const table = getActiveTable();
    let filteredRows = rows.slice();

    if (table.searchable && state.search.trim()) {
      const query = state.search.trim().toLowerCase();
      filteredRows = filteredRows.filter(function (row) {
        return row.join(" ").toLowerCase().includes(query);
      });
    }

    if (table.sortable && state.sortColumn !== null) {
      filteredRows.sort(function (rowA, rowB) {
        const compare = compareValues(rowA[state.sortColumn], rowB[state.sortColumn]);
        return state.sortDirection === "asc" ? compare : -compare;
      });
    }

    return filteredRows;
  }

  function renderTable() {
    const table = getActiveTable();
    const searchInput = byId("table-search");
    const thead = byId("results-table").querySelector("thead");
    const tbody = byId("results-table").querySelector("tbody");
    const caption = byId("table-caption");

    searchInput.disabled = !table.searchable;
    searchInput.placeholder = table.searchable
      ? "Search rows..."
      : "Search disabled for this table";

    const headerRow = document.createElement("tr");
    table.columns.forEach(function (columnName, columnIndex) {
      const th = document.createElement("th");
      if (table.sortable) {
        const button = document.createElement("button");
        button.type = "button";

        let sortMarker = "";
        if (state.sortColumn === columnIndex) {
          sortMarker = state.sortDirection === "asc" ? " ^" : " v";
        }

        button.textContent = columnName + sortMarker;
        button.addEventListener("click", function () {
          if (state.sortColumn === columnIndex) {
            state.sortDirection = state.sortDirection === "asc" ? "desc" : "asc";
          } else {
            state.sortColumn = columnIndex;
            state.sortDirection = "asc";
          }
          renderTable();
        });
        th.appendChild(button);
      } else {
        th.textContent = columnName;
      }
      headerRow.appendChild(th);
    });

    thead.innerHTML = "";
    thead.appendChild(headerRow);

    const rows = applyTableFilters(table.rows);
    tbody.innerHTML = "";

    rows.forEach(function (row) {
      const tr = document.createElement("tr");
      if (row.some(function (cell) { return String(cell) === "Ours"; })) {
        tr.classList.add("ours-row");
      }

      row.forEach(function (cell) {
        const td = document.createElement("td");
        td.textContent = cell;
        tr.appendChild(td);
      });

      tbody.appendChild(tr);
    });

    caption.textContent = table.title + " " + table.caption;
  }

  function renderVideos() {
    const groupsContainer = byId("video-groups");
    groupsContainer.innerHTML = "";

    const groupOrder = [
      "Software-in-the-loop (SIL)",
      "Hardware-in-the-loop (HIL)",
      "Additional Scenarios"
    ];

    groupOrder.forEach(function (groupName) {
      const videos = VIDEOS.filter(function (item) {
        return item.group === groupName;
      });

      if (!videos.length) return;

      const section = document.createElement("section");
      section.className = "video-group";

      const title = document.createElement("h3");
      title.textContent = groupName;
      section.appendChild(title);

      const grid = document.createElement("div");
      grid.className = "video-grid";

      videos.forEach(function (video) {
        const card = document.createElement("article");
        card.className = "video-card";

        let media;
        if (video.status === "available") {
          media =
            '<video controls preload="metadata">' +
            '<source src="' + video.file + '" type="video/mp4">' +
            "Your browser does not support HTML5 video." +
            "</video>";
        } else {
          media = '<div class="figure-placeholder">Media pending release</div>';
        }

        card.innerHTML =
          media +
          '<div class="video-meta">' +
          "<h4>" + video.title + "</h4>" +
          "<p>" + video.note + "</p>" +
          "</div>";

        grid.appendChild(card);
      });

      section.appendChild(grid);
      groupsContainer.appendChild(section);
    });
  }

  function wireDownloads() {
    byId("download-paper").href = SITE_META.downloads.paper;

    ["download-code"].forEach(function (id) {
      const element = byId(id);
      if (!element) return;
      element.addEventListener("click", function (event) {
        event.preventDefault();
        showToast("Resource is pending release.");
      });
    });
  }

  function wireCitation() {
    byId("bibtex-content").textContent = BIBTEX;
    const copyButton = byId("copy-bibtex");

    copyButton.addEventListener("click", function () {
      navigator.clipboard.writeText(BIBTEX).then(
        function () {
          const original = copyButton.textContent;
          copyButton.textContent = "Copied";
          showToast("BibTeX copied to clipboard.");
          setTimeout(function () {
            copyButton.textContent = original;
          }, 1400);
        },
        function () {
          showToast("Copy failed. Please copy manually.");
        }
      );
    });
  }

  function wireTableSearch() {
    const searchInput = byId("table-search");
    searchInput.addEventListener("input", function () {
      state.search = searchInput.value;
      renderTable();
    });
  }

  function wireNavigation() {
    const navToggle = document.querySelector(".nav-toggle");
    const navLinks = document.querySelector(".nav-links");

    navToggle.addEventListener("click", function () {
      const isOpen = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });

    document.querySelectorAll(".nav-link").forEach(function (link) {
      link.addEventListener("click", function () {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });

    document.querySelectorAll('a[href^="#"]').forEach(function (anchor) {
      anchor.addEventListener("click", function (event) {
        const href = anchor.getAttribute("href");
        if (!href || href === "#") return;
        const target = document.querySelector(href);
        if (!target) return;
        event.preventDefault();
        const offset = 74;
        const targetTop = target.getBoundingClientRect().top + window.pageYOffset - offset;
        window.scrollTo({ top: targetTop, behavior: "smooth" });
      });
    });

    window.addEventListener("scroll", function () {
      const scrollPosition = window.scrollY + 120;
      let current = "home";

      sectionIds.forEach(function (id) {
        const section = byId(id);
        if (section && section.offsetTop <= scrollPosition) {
          current = id;
        }
      });

      document.querySelectorAll(".nav-link").forEach(function (link) {
        link.classList.toggle("active", link.getAttribute("href") === "#" + current);
      });
    });
  }

  function wireRevealAnimations() {
    const observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12 }
    );

    document.querySelectorAll("[data-reveal]").forEach(function (element) {
      observer.observe(element);
    });
  }

  function bootstrap() {
    renderHero();
    renderHighlights();
    renderAbstract();
    renderMethod();
    wireTableTabs();
    renderTableTabs();
    renderTable();
    renderVideos();
    wireDownloads();
    wireCitation();
    wireTableSearch();
    wireNavigation();
    wireRevealAnimations();
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
