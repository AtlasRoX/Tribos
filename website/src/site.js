// Tribos homepage: headings that rise, the played run, tabs, the wall of methods, menu, copy buttons and the film.
// The drawn scenes are in world.js.
(function () {
  "use strict";

  var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------------------------------------------------------------- reveal on scroll
  var items = document.querySelectorAll(".rise");
  if ("IntersectionObserver" in window && !reduced) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) {
          e.target.classList.add("in");
          io.unobserve(e.target);
        }
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.06 });
    items.forEach(function (el) { io.observe(el); });
  } else {
    items.forEach(function (el) { el.classList.add("in"); });
  }

  // ---------------------------------------------------------------- the header stands on the sky, then on the night
  var header = document.querySelector("[data-header]");
  if (header) {
    var edge = function () { header.classList.toggle("solid", window.scrollY > 24); };
    window.addEventListener("scroll", edge, { passive: true });
    edge();
  }

  // ---------------------------------------------------------------- the played run
  var consoleEl = document.querySelector("[data-console]");
  if (consoleEl) {
    var tabs = Array.prototype.slice.call(consoleEl.querySelectorAll("[data-tab]"));
    var panels = {};
    consoleEl.querySelectorAll("[data-scenario]").forEach(function (p) { panels[p.getAttribute("data-scenario")] = p; });
    var timers = [];
    var autoplay = !reduced;
    var current = 0;
    var STEP_MS = 620;
    var HOLD_MS = 3200;

    var clear = function () { timers.forEach(clearTimeout); timers = []; };

    var show = function (index, play) {
      clear();
      current = index;
      tabs.forEach(function (t, i) {
        var on = i === index;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        var bar = t.querySelector(".progress");
        if (bar) { bar.classList.remove("run"); void bar.offsetWidth; }
      });
      var key = tabs[index].getAttribute("data-tab");
      Object.keys(panels).forEach(function (k) { panels[k].hidden = k !== key; });
      var steps = panels[key].querySelectorAll(".step");
      if (!play) {
        steps.forEach(function (s) { s.classList.add("on"); });
        return;
      }
      steps.forEach(function (s) { s.classList.remove("on"); });
      steps.forEach(function (s, i) {
        timers.push(setTimeout(function () { s.classList.add("on"); }, 250 + i * STEP_MS));
      });
      var total = 250 + steps.length * STEP_MS + HOLD_MS;
      if (autoplay) {
        var bar = tabs[index].querySelector(".progress");
        if (bar) { bar.style.setProperty("--dur", total + "ms"); bar.classList.add("run"); }
        timers.push(setTimeout(function () { show((index + 1) % tabs.length, true); }, total));
      }
    };

    tabs.forEach(function (t, i) {
      t.addEventListener("click", function () {
        autoplay = false;
        show(i, !reduced);
      });
      t.addEventListener("keydown", function (e) {
        var n = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (!n) return;
        e.preventDefault();
        var next = (i + n + tabs.length) % tabs.length;
        tabs[next].focus();
        autoplay = false;
        show(next, !reduced);
      });
    });

    // Play when the console comes into view; pause when it leaves.
    if ("IntersectionObserver" in window && !reduced) {
      var started = false;
      new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting && !started) { started = true; show(current, true); }
          else if (!e.isIntersecting && started) { clear(); started = false; }
        });
      }, { threshold: 0.35 }).observe(consoleEl);
    } else {
      show(0, false);
    }
  }

  // ---------------------------------------------------------------- tabs: the questions, and the stops on the road
  document.querySelectorAll("[data-tabs]").forEach(function (box) {
    var all = Array.prototype.slice.call(box.querySelectorAll("[role=tab]"));
    var pick = function (index, focus) {
      all.forEach(function (t, i) {
        t.setAttribute("aria-selected", String(i === index));
        t.tabIndex = i === index ? 0 : -1;
        document.getElementById(t.getAttribute("aria-controls")).hidden = i !== index;
      });
      if (focus) all[index].focus();
      box.dispatchEvent(new Event("pick"));
    };
    all.forEach(function (t, i) {
      t.addEventListener("click", function () {
        pick(i);
        // Show the whole panel: under its tabs on a wide page, alone on a phone.
        var panel = document.getElementById(t.getAttribute("aria-controls"));
        var r = panel.getBoundingClientRect();
        var how = reduced ? "auto" : "smooth";
        if (window.innerWidth >= 640 && r.bottom > window.innerHeight) box.scrollIntoView({ block: "start", behavior: how });
        else if (r.top < 64 || r.top > window.innerHeight * 0.75) panel.scrollIntoView({ block: "center", behavior: how });
      });
      t.addEventListener("keydown", function (e) {
        var n = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (!n) return;
        e.preventDefault();
        pick((i + n + all.length) % all.length, true);
      });
    });
  });

  // ---------------------------------------------------------------- the wall of methods
  document.querySelectorAll("[data-methods]").forEach(function (box) {
    var wall = box.querySelector("[data-wall]");
    var picks = box.querySelectorAll("[data-pick]");
    picks.forEach(function (b) {
      b.addEventListener("click", function () {
        var on = b.getAttribute("aria-pressed") !== "true";
        picks.forEach(function (x) { x.setAttribute("aria-pressed", String(on && x === b)); });
        wall.classList.toggle("picked", on);
        wall.querySelectorAll("[data-kind]").forEach(function (t) {
          t.classList.toggle("hot", on && t.getAttribute("data-kind") === b.getAttribute("data-pick"));
        });
      });
    });
  });

  // ---------------------------------------------------------------- mobile menu
  var toggle = document.querySelector("[data-menu-toggle]");
  var menu = document.querySelector("[data-menu]");
  if (toggle && menu) {
    toggle.addEventListener("click", function () {
      var open = toggle.getAttribute("aria-expanded") === "true";
      toggle.setAttribute("aria-expanded", String(!open));
      menu.classList.toggle("hidden", open);
    });
    menu.addEventListener("click", function (e) {
      if (e.target.closest("a")) {
        toggle.setAttribute("aria-expanded", "false");
        menu.classList.add("hidden");
      }
    });
  }

  // ---------------------------------------------------------------- copy buttons
  document.querySelectorAll("[data-copy]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var target = document.querySelector(btn.getAttribute("data-copy"));
      if (!target) return;
      var label = btn.textContent;
      var done = function (text) {
        btn.textContent = text;
        setTimeout(function () { btn.textContent = label; }, 1600);
      };
      var select = function () {
        var range = document.createRange();
        range.selectNodeContents(target);
        var sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(target.innerText).then(function () { done("Copied"); }, function () { select(); done("Selected"); });
      } else {
        select();
        done("Selected");
      }
    });
  });

  // ---------------------------------------------------------------- the film: its silent part plays while it can be seen
  var film = document.querySelector("[data-film]");
  if (film) {
    var video = film.querySelector("video");
    var button = film.querySelector("[data-film-toggle]");
    var wanted = !reduced;
    var label = function () { button.textContent = video.paused ? "Play" : "Pause"; };
    var start = function () { var p = video.play(); if (p) p.catch(function () {}); };
    video.addEventListener("play", label);
    video.addEventListener("pause", label);
    button.addEventListener("click", function () {
      wanted = video.paused;
      if (wanted) start(); else video.pause();
    });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        if (entries[0].isIntersecting && wanted) start(); else video.pause();
      }, { threshold: 0.25 }).observe(video);
    }
  }
})();
