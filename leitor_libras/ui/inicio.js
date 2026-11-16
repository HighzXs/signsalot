// Tela inicial: desenha as mãos de exemplo e abre o leitor.
(function () {
  "use strict";
  var params = new URLSearchParams(location.search);
  var demoPadrao = params.get("demo") === "1";
  var CONEXOES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
  var PALAVRA = ["A", "M", "O", "R"];
  var NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, pai) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (pai) pai.appendChild(e);
    return e;
  }

  function desenharMaos(dados) {
    var grade = document.getElementById("grade");
    var figuras = [];
    PALAVRA.forEach(function (letra) {
      var pts = dados[letra];
      if (!pts) return;
      var fig = document.createElement("figure");
      fig.className = "mao";
      var svg = el("svg", { viewBox: "-0.04 -0.04 1.08 1.08", "aria-hidden": "true" }, fig);
      CONEXOES.forEach(function (c) {
        el("line", { "class": "osso", x1: pts[c[0]][0], y1: pts[c[0]][1], x2: pts[c[1]][0], y2: pts[c[1]][1] }, svg);
      });
      pts.forEach(function (p) { el("circle", { "class": "ponto", cx: p[0], cy: p[1], r: 0.017 }, svg); });
      var cap = document.createElement("figcaption");
      cap.textContent = letra;
      fig.appendChild(cap);
      grade.appendChild(fig);
      figuras.push(fig);
    });
    if (!figuras.length) return;
    var i = 0;
    function passo() {
      figuras.forEach(function (f, j) { f.classList.toggle("ativa", j === i); });
      i = (i + 1) % figuras.length;
    }
    passo();
    if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) setInterval(passo, 1600);
  }

  fetch("/maos.json").then(function (r) { return r.json(); }).then(desenharMaos).catch(function () {});

  fetch("/api/estado").then(function (r) { return r.json(); }).then(function (e) {
    var n = (e.letras_modelo || []).length;
    if (n) document.getElementById("modelo").textContent =
      "O modelo conhece " + n + " das 26 letras: " + e.letras_modelo.join(" ");
  }).catch(function () {});

  // ---------- escolher a câmera ----------
  var seletor = document.getElementById("camera");
  var timerCams = 0;
  function preencherCameras(r) {
    var escolhida = seletor.value !== "" ? seletor.value : String(r.padrao);
    seletor.textContent = "";
    r.cameras.forEach(function (c) {
      var o = document.createElement("option");
      o.value = String(c.indice);
      o.textContent = c.nome;
      seletor.appendChild(o);
    });
    if (r.procurando && !r.cameras.length) {
      var p = document.createElement("option");
      p.value = "";
      p.textContent = "Procurando…";
      seletor.appendChild(p);
    } else if (!r.procurando && !r.cameras.length) {
      var n = document.createElement("option");
      n.value = String(r.padrao);
      n.textContent = "Nenhuma encontrada (tentar a " + r.padrao + ")";
      seletor.appendChild(n);
    }
    for (var i = 0; i < seletor.options.length; i++) {
      if (seletor.options[i].value === escolhida) seletor.value = escolhida;
    }
  }
  function buscarCameras(atualizar) {
    clearTimeout(timerCams);
    fetch("/api/cameras" + (atualizar ? "?atualizar=1" : ""), { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (r) {
        preencherCameras(r);
        if (r.procurando) timerCams = setTimeout(function () { buscarCameras(false); }, 500);
      }).catch(function () {});
  }
  buscarCameras(false);
  document.getElementById("camera-procurar").addEventListener("click", function () { buscarCameras(true); });

  var botao = document.getElementById("play");
  var rotulo = document.getElementById("play-rotulo");
  var dica = document.getElementById("play-dica");
  var erro = document.getElementById("erro");

  function comecar(demo) {
    botao.disabled = true;
    rotulo.textContent = "Abrindo…";
    dica.textContent = demo ? "Preparando a demonstração" : "Procurando a câmera";
    erro.hidden = true;
    fetch("/api/acao", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Leitor": "1" },
      body: JSON.stringify(demo || seletor.value === "" ? { acao: "iniciar", demo: demo }
                                                        : { acao: "iniciar", demo: false, camera: parseInt(seletor.value, 10) })
    }).then(function (r) {
      if (!r.ok) throw new Error("O programa recusou o comando.");
      location.href = "/leitor" + (demo ? "?demo=1" : "");
    }).catch(function (e) {
      botao.disabled = false;
      rotulo.textContent = "Começar";
      dica.textContent = "Abre a câmera e começa a ler";
      erro.textContent = "Não consegui começar: " + e.message;
      erro.hidden = false;
    });
  }

  botao.addEventListener("click", function () { comecar(demoPadrao); });
  document.getElementById("demo").addEventListener("click", function () { comecar(true); });
  document.addEventListener("keydown", function (ev) {
    if ((ev.key === "Enter" || ev.key === " ") && document.activeElement === document.body) {
      ev.preventDefault();
      comecar(demoPadrao);
    }
  });
})();
