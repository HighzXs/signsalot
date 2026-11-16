// Tela do leitor: pergunta o estado ao programa ~10 vezes por segundo e desenha.
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var demo = new URLSearchParams(location.search).get("demo") === "1";
  var ALFABETO = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

  function acao(corpo) {
    return fetch("/api/acao", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Leitor": "1" },
      body: JSON.stringify(corpo)
    }).catch(function () {});
  }
  function pct(v) { return Math.round(v * 100) + "%"; }
  function dec(v) { return v.toFixed(1).replace(".", ","); }

  // ---------- peças que só mudam quando o modelo muda ----------
  var celulas = {};
  var letrasDoModelo = null;
  function montarAlfabeto(conhecidas) {
    letrasDoModelo = conhecidas.join("");
    var caixa = $("letras");
    caixa.textContent = "";
    celulas = {};
    ALFABETO.forEach(function (l) {
      var s = document.createElement("span");
      s.textContent = l;
      if (conhecidas.indexOf(l) >= 0) s.className = "conhecida";
      caixa.appendChild(s);
      celulas[l] = s;
    });
    $("alfabeto-titulo").textContent = "O modelo conhece " + conhecidas.length + " das 26 letras";
  }

  var ultimasSugestoes = "";
  function montarSugestoes(lista, idiomaLigado, disponivel) {
    var chave = JSON.stringify([lista, idiomaLigado, disponivel]);
    if (chave === ultimasSugestoes) return;
    ultimasSugestoes = chave;
    var caixa = $("sugestoes");
    caixa.textContent = "";
    if (!disponivel || !idiomaLigado) {
      var n = document.createElement("span");
      n.className = "sug-nota";
      n.textContent = disponivel ? "Ajuda do português desligada: sem sugestões." : "Sem o modelo de idioma: sem sugestões.";
      caixa.appendChild(n);
      return;
    }
    if (!lista.length) {
      var v = document.createElement("span");
      v.className = "sug-nota";
      v.textContent = "As sugestões aparecem depois das primeiras letras.";
      caixa.appendChild(v);
      return;
    }
    lista.forEach(function (palavra, i) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      var num = document.createElement("i");
      num.textContent = String(i + 1);
      b.appendChild(num);
      b.appendChild(document.createTextNode(palavra));
      b.setAttribute("aria-label", "Aceitar a palavra " + palavra + " (tecla " + (i + 1) + ")");
      b.addEventListener("click", function () { acao({ acao: "sugestao", numero: i }); b.blur(); });
      caixa.appendChild(b);
    });
  }

  // ---------- vídeo ----------
  var imgLigada = false;
  function ligarVideo(ligar) {
    var img = $("img");
    if (ligar && !imgLigada) { img.src = "/video?t=" + Date.now(); imgLigada = true; }
    if (!ligar && imgLigada) { img.removeAttribute("src"); imgLigada = false; }
  }
  function mensagem(titulo, detalhe, acoes) {
    var msg = $("video-msg");
    msg.classList.remove("oculta");
    $("video-titulo").textContent = titulo;
    $("video-detalhe").textContent = detalhe || "";
    $("video-acoes").hidden = !acoes;
  }

  // ---------- trocar de câmera ----------
  var camAtual = null;      // número da câmera em uso (null = demonstração ou parada)
  var emDemo = false;
  var listaCams = null;
  var menuAberto = false;
  var timerCams = 0;

  function nomeDaCamera(indice) {
    if (listaCams) {
      for (var i = 0; i < listaCams.cameras.length; i++) {
        if (listaCams.cameras[i].indice === indice) return listaCams.cameras[i].nome;
      }
    }
    return "Câmera " + indice;
  }
  function rotuloCamera() {
    $("camera-nome").textContent = emDemo ? "Demonstração" : camAtual !== null ? nomeDaCamera(camAtual) : "Câmera";
    $("b-camera").disabled = emDemo;
    $("b-camera").title = emDemo ? "A demonstração não usa câmera." : "";
  }
  function desenharMenu() {
    var lista = $("menu-lista");
    lista.textContent = "";
    var cams = listaCams ? listaCams.cameras : [];
    cams.forEach(function (c) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "item";
      if (c.indice === camAtual) b.setAttribute("aria-current", "true");
      var nome = document.createElement("span");
      nome.textContent = c.nome;
      b.appendChild(nome);
      if (c.indice === camAtual) {
        var uso = document.createElement("small");
        uso.textContent = "em uso";
        b.appendChild(uso);
      }
      b.addEventListener("click", function () {
        fecharMenu();
        if (c.indice !== camAtual) acao({ acao: "camera", indice: c.indice });
      });
      lista.appendChild(b);
    });
    var nota = $("menu-nota");
    if (!listaCams || listaCams.procurando) nota.textContent = "Procurando câmeras…";
    else if (!cams.length) nota.textContent = "Nenhuma câmera encontrada. Conecte uma e procure de novo.";
    else nota.textContent = "O nome aparece se o pacote pygrabber estiver instalado.";
    rotuloCamera();
  }
  function buscarCameras(atualizar) {
    clearTimeout(timerCams);
    fetch("/api/cameras" + (atualizar ? "?atualizar=1" : ""), { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (r) {
        listaCams = r;
        desenharMenu();
        if (r.procurando && menuAberto) timerCams = setTimeout(function () { buscarCameras(false); }, 500);
      })
      .catch(function () {});
  }
  function abrirMenu() {
    if ($("b-camera").disabled) return;
    menuAberto = true;
    $("menu-camera").hidden = false;
    $("b-camera").setAttribute("aria-expanded", "true");
    desenharMenu();
    buscarCameras(false);
  }
  function fecharMenu() {
    menuAberto = false;
    clearTimeout(timerCams);
    $("menu-camera").hidden = true;
    $("b-camera").setAttribute("aria-expanded", "false");
  }
  function alternarMenu() { if (menuAberto) fecharMenu(); else abrirMenu(); }

  // ---------- atualização ----------
  var anteriorAceitas = null;
  var flashLetra = 0;
  var tempoDragando = false;

  function desenhar(e) {
    // câmera em uso
    var demoAgora = !!e.fonte && e.camera === null;
    var novaCam = e.fonte ? e.camera : camAtual;
    if (novaCam !== camAtual || demoAgora !== emDemo) {
      camAtual = novaCam;
      emDemo = demoAgora;
      rotuloCamera();
      if (menuAberto) desenharMenu();
    }

    // status da barra de cima
    var ponto = $("st-ponto"), st = $("st-texto");
    ponto.className = "ponto";
    if (e.erro) { ponto.classList.add("erro"); st.textContent = "Sem imagem"; }
    else if (!e.rodando) { st.textContent = "Parado"; }
    else if (!e.fonte) { st.textContent = "Abrindo a câmera…"; }
    else if (e.mao) { ponto.classList.add("ok"); st.textContent = "Mão detectada" + (e.lado ? " (" + e.lado + ")" : ""); }
    else { st.textContent = "Mostre a mão para a câmera"; }
    $("st-fps").textContent = e.rodando && e.fonte ? Math.round(e.fps) + " fps · " + e.fonte : "";

    // vídeo e mensagens por cima dele
    var pronto = e.rodando && e.fonte && !e.erro;
    ligarVideo(pronto);
    if (e.erro) mensagem("Não consegui ler a câmera", e.erro, true);
    else if (!e.rodando) mensagem("A câmera está parada", "Aperte Começar para ligar de novo.", true);
    else if (!e.fonte) mensagem("Abrindo a câmera…", demo ? "Preparando a demonstração." : "Pode levar alguns segundos.", false);
    else $("video-msg").classList.add("oculta");
    $("tentar").textContent = e.rodando ? "Tentar de novo" : "Começar";

    // alfabeto
    if (letrasDoModelo !== e.letras_modelo.join("")) montarAlfabeto(e.letras_modelo);
    var atual = e.mao && e.valida ? e.letra : null;
    Object.keys(celulas).forEach(function (l) { celulas[l].classList.toggle("atual", l === atual); });

    // letra grande e barras
    var letra = $("letra");
    var caixaLetra = letra.parentNode;
    if (e.mao && e.letra) {
      letra.textContent = e.letra;
      letra.className = "letra" + (e.valida ? "" : " incerta");
    } else {
      letra.textContent = "—";
      letra.className = "letra vazia";
    }
    $("v-precisao").textContent = e.mao ? pct(e.confianca) : "--";
    $("b-precisao").style.width = e.mao ? pct(e.confianca) : "0%";
    var confirmada = e.mao && e.valida && e.bloqueada === e.letra && e.progresso >= 1;
    $("r-segure").textContent = confirmada ? "Confirmada" : "Segure para confirmar";
    $("v-segure").textContent = e.mao && e.valida ? pct(e.progresso) : "--";
    $("b-segure").style.width = e.mao && e.valida ? pct(e.progresso) : "0%";

    var troca = $("troca");
    if (e.troca) {
      troca.innerHTML = 'A câmera viu <b></b><em>→</em>o idioma escolheu <b></b>';
      var bs = troca.getElementsByTagName("b");
      bs[0].textContent = e.troca.camera;
      bs[1].textContent = e.troca.idioma;
    } else if (e.mao && e.letra && !e.valida) {
      troca.textContent = "Incerto: abaixo da confiança mínima, a letra não entra.";
    } else {
      troca.textContent = "";
    }

    // letra aceita: pisca a caixa e a célula do alfabeto
    if (anteriorAceitas !== null && e.aceitas > anteriorAceitas) {
      caixaLetra.classList.add("aceita");
      if (celulas[e.ultima_aceita]) celulas[e.ultima_aceita].classList.add("aceita");
      var alvo = e.ultima_aceita;
      clearTimeout(flashLetra);
      flashLetra = setTimeout(function () {
        caixaLetra.classList.remove("aceita");
        if (celulas[alvo]) celulas[alvo].classList.remove("aceita");
      }, 700);
    }
    anteriorAceitas = e.aceitas;

    // texto
    $("texto-corpo").textContent = e.texto;
    $("texto-vazio").hidden = e.texto.length > 0;
    $("contagem").textContent = e.texto.length + (e.texto.length === 1 ? " caractere" : " caracteres");
    var area = $("texto-area");
    area.scrollTop = area.scrollHeight;
    montarSugestoes(e.sugestoes, e.config.idioma, e.idioma_disponivel);

    // ajustes (não briga com quem está arrastando)
    var chave = $("s-idioma");
    chave.setAttribute("aria-checked", e.config.idioma ? "true" : "false");
    chave.disabled = !e.idioma_disponivel;
    $("idioma-dica").textContent = e.idioma_disponivel
      ? "Escolhe entre letras parecidas pelo que já foi escrito."
      : "O arquivo do modelo de idioma não foi encontrado (modelos/lm_ptbr.json).";
    if (document.activeElement !== $("i-tempo")) $("i-tempo").value = e.config.tempo;
    if (document.activeElement !== $("i-confianca")) $("i-confianca").value = e.config.confianca;
    $("v-tempo").textContent = dec(e.config.tempo) + " s";
    if (document.activeElement !== $("i-pausa")) $("i-pausa").value = e.config.pausa_espaco;
    $("v-pausa").textContent = e.config.pausa_espaco > 0 ? dec(e.config.pausa_espaco) + " s" : "Desligado";
    $("v-confianca").textContent = pct(e.config.confianca);
    document.querySelectorAll(".segmentos button").forEach(function (b) {
      b.setAttribute("aria-pressed", b.dataset.mao === e.config.mao ? "true" : "false");
    });

    var nota = e.letras_modelo.length + " letras no modelo";
    if (e.banco) nota += " · banco: " + e.banco + (e.n_amostras ? ", " + e.n_amostras.toLocaleString("pt-BR") + " amostras" : "");
    if (e.acuracia != null) nota += " · acurácia estimada no treino: " + dec(e.acuracia * 100) + "%" + (e.validacao ? " (" + e.validacao + ")" : "");
    else nota += " · acurácia ainda não medida";
    nota += ". Treinado com poucas pessoas: com a sua mão pode errar mais.";
    $("nota-modelo").textContent = nota;
  }

  function perguntar() {
    fetch("/api/estado", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(desenhar)
      .catch(function () {
        $("st-texto").textContent = "O programa não responde";
        $("st-ponto").className = "ponto erro";
      })
      .then(function () { setTimeout(perguntar, 100); });
  }

  // ---------- comandos ----------
  function ouvir() {
    var texto = $("texto-corpo").textContent.trim();
    if (!texto || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    var fala = new SpeechSynthesisUtterance(texto.toLowerCase());
    fala.lang = "pt-BR";
    window.speechSynthesis.speak(fala);
  }
  function parar() {
    acao({ acao: "parar" }).then(function () { location.href = "/"; });
  }
  function ligar() { acao({ acao: "iniciar", demo: demo }); }

  function ligarBotao(id, fn) {
    $(id).addEventListener("click", function (ev) { fn(); ev.currentTarget.blur(); });
  }
  ligarBotao("b-espaco", function () { acao({ acao: "espaco" }); });
  ligarBotao("b-apagar", function () { acao({ acao: "apagar" }); });
  ligarBotao("b-limpar", function () { acao({ acao: "limpar" }); });
  ligarBotao("b-ouvir", ouvir);
  ligarBotao("parar", parar);
  ligarBotao("tentar", ligar);
  $("b-camera").addEventListener("click", function (ev) { alternarMenu(); ev.currentTarget.blur(); });
  $("camera-atualizar").addEventListener("click", function () { listaCams = null; desenharMenu(); buscarCameras(true); });
  document.addEventListener("click", function (ev) {
    if (menuAberto && !ev.target.closest(".camera-menu")) fecharMenu();
  });
  $("marca").addEventListener("click", function (ev) { ev.preventDefault(); parar(); });
  $("s-idioma").addEventListener("click", function (ev) { acao({ acao: "idioma" }); ev.currentTarget.blur(); });

  var esperando = 0;
  function enviarConfig(campo, valor) {
    clearTimeout(esperando);
    esperando = setTimeout(function () { var c = { acao: "config" }; c[campo] = valor; acao(c); }, 80);
  }
  $("i-tempo").addEventListener("input", function (ev) {
    $("v-tempo").textContent = dec(parseFloat(ev.target.value)) + " s";
    enviarConfig("tempo", parseFloat(ev.target.value));
  });
  $("i-confianca").addEventListener("input", function (ev) {
    $("v-confianca").textContent = pct(parseFloat(ev.target.value));
    enviarConfig("confianca", parseFloat(ev.target.value));
  });
  $("i-pausa").addEventListener("input", function (ev) {
    var v = parseFloat(ev.target.value);
    $("v-pausa").textContent = v > 0 ? dec(v) + " s" : "Desligado";
    enviarConfig("pausa_espaco", v);
  });
  document.querySelectorAll(".segmentos button").forEach(function (b) {
    b.addEventListener("click", function () { acao({ acao: "config", mao: b.dataset.mao }); b.blur(); });
  });

  document.addEventListener("keydown", function (ev) {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    var k = ev.key, feito = true;
    if (k === " ") acao({ acao: "espaco" });
    else if (k === "Backspace") acao({ acao: "apagar" });
    else if (k === "c" || k === "C") acao({ acao: "limpar" });
    else if (k === "p" || k === "P") acao({ acao: "idioma" });
    else if (k === "o" || k === "O") ouvir();
    else if (k === "t" || k === "T") alternarMenu();
    else if (k === "Escape") { if (menuAberto) fecharMenu(); else parar(); }
    else if (k >= "1" && k <= "5") acao({ acao: "sugestao", numero: parseInt(k, 10) - 1 });
    else feito = false;
    if (feito) ev.preventDefault();
  });

  perguntar();
})();
