(() => {
  "use strict";
  const { Market, Bot, seats, suits } = Figgie;
  const symbols = ["♠", "♣", "♥", "♦"];
  const names = {
    human: "You",
    consensus: "Consensus",
    counterparty: "Counterparty",
    hybrid: "Hybrid",
  };
  const $ = (id) => document.getElementById(id);
  const key = "figgiebench.table.v1";
  const lessonKey = "figgiebench.table.lesson.v1";
  let game,
    roles,
    bots,
    human,
    selected = 0,
    original,
    moves,
    error = "";
  let lesson = null,
    paused = null,
    training = null;
  let lastMarketView;
  let flashTimer;
  const course = new Figgie.Course(beginTraining);
  const finished = () => (lesson ? lesson.done : game.turn >= 96);
  const name = (p) => (lesson && p !== 0 ? "Seat " + (p + 1) : names[roles[p]]);
  const pip = (s) =>
    '<i class="pip ' + (s >= 2 ? "red" : "") + '">' + symbols[s] + "</i>";

  function advance(actor, action) {
    const events = game.apply(actor, action);
    for (const event of events) for (const bot of bots) bot?.observe(event);
    game.turn++;
  }
  function toHuman() {
    while (!finished() && game.turn % 4 !== human) {
      const actor = game.turn % 4;
      advance(actor, bots[actor].act(game.view(actor)));
    }
  }
  function suggestPrice() {
    const q = game.book[selected];
    $("price").value = Figgie.priceHint(q, game.cash[human]) ?? "";
    $("price").placeholder = Figgie.lockedSpread(q) ? "Spread closed" : "";
  }
  function start(seat, hands, history = []) {
    human = seat;
    roles = ["consensus", "counterparty", "hybrid"];
    roles.splice(human, 0, "human");
    game = new Market(hands);
    original = game.hands.map((h) => [...h]);
    moves = [];
    bots = roles.map((r, i) =>
      r === "human" ? null : new Bot(r, game.view(i)),
    );
    selected = 0;
    error = "";
    if (!hands) {
      clearTimeout(flashTimer);
      $("trade-flash").replaceChildren();
      lastMarketView = { game, book: game.view(human).book, count: 0 };
    }
    toHuman();
    for (const action of history) {
      if (finished()) throw Error("Invalid saved round.");
      advance(human, action);
      moves.push(action);
      toHuman();
    }
    suggestPrice();
  }
  function save() {
    if (training) {
      saveLesson();
      return;
    }
    try {
      sessionStorage.setItem(key, JSON.stringify({ human, original, moves }));
    } catch {
      /* Gameplay also works when the browser disables tab storage. */
    }
  }
  function trainingSnapshot() {
    return {
      training,
      selected,
      price: $("price").value,
      step: lesson?.step,
      original: training === "solo" ? original : null,
      moves: [...moves],
    };
  }
  function saveLesson() {
    try {
      if (!training) sessionStorage.removeItem(lessonKey);
      else
        sessionStorage.setItem(lessonKey, JSON.stringify(trainingSnapshot()));
    } catch {
      /* The course still works without storage. */
    }
  }
  function play(action) {
    if (finished()) return;
    if (lesson) {
      try {
        lesson.play(action, advance);
        suggestPrice();
        error = "";
        if (lesson.done) course.completeTable("guided");
      } catch (e) {
        error = e.message;
      }
      saveLesson();
      render();
      return;
    }
    try {
      advance(human, action);
    } catch (e) {
      error = e.message;
      render();
      return;
    }
    error = "";
    moves.push(action);
    toHuman();
    suggestPrice();
    if (training === "solo" && finished()) course.completeTable("solo");
    save();
    render();
  }

  function showIntro() {
    $("intro").hidden = false;
    $("academy").hidden = true;
    $("play-area").hidden = true;
    $("tutorial-button").disabled = true;
    location.replace("#learn");
    Figgie.colorSuits($("intro"));
  }
  function showGame() {
    $("intro").hidden = true;
    $("academy").hidden = true;
    $("play-area").hidden = false;
    location.replace("#table");
    render();
    $("tutorial-button").focus();
  }
  function showCourse(chapter, page) {
    $("intro").hidden = true;
    $("play-area").hidden = true;
    $("academy").hidden = false;
    course.open(chapter, page);
    $("tutorial-button").disabled = true;
    $("chapter-title").focus();
  }

  function beginTraining(mode, restore) {
    restore ??= course.paused[mode];
    paused = {
      game,
      roles,
      bots,
      human,
      original,
      moves,
      selected,
      error,
      price: $("price").value,
    };
    training = mode;
    $("play-area").hidden = false;
    $("academy").hidden = true;
    if (mode === "solo") start(3, restore?.original, restore?.moves);
    else {
      lesson = new Figgie.Tutorial();
      game = new Market(Figgie.tutorialHands);
      roles = ["human", "script", "script", "script"];
      bots = [null, null, null, null];
      human = 0;
      moves = [];
      selected = 1;
      error = "";
      if (restore) {
        while (!lesson.done && lesson.step < restore.step) {
          const step = lesson.current;
          if (step.select != null) lesson.select(step.select);
          else lesson.play(step.action, advance);
        }
      }
    }
    if (restore && seats.includes(restore.selected))
      selected = restore.selected;
    if (restore?.price != null) $("price").value = restore.price;
    else suggestPrice();
    saveLesson();
    render();
    $("lesson-title").focus();
  }

  function leaveLesson() {
    if (!training) return;
    const completed = finished(),
      chapter = course.chapter;
    course.preserve(training, completed ? null : trainingSnapshot());
    ({ game, roles, bots, human, original, moves, selected, error } = paused);
    $("price").value = paused.price;
    paused = null;
    lesson = null;
    training = null;
    saveLesson();
    render();
    showCourse(completed ? chapter + 1 : chapter);
  }

  function renderLesson() {
    for (const el of document.querySelectorAll(".next-control"))
      el.classList.remove("next-control");
    $("coach").hidden = !training;
    $("tutorial-button").disabled = Boolean(training);
    $("learn").disabled = Boolean(training);
    $("setup-button").disabled = Boolean(training);
    if (!training) return;
    $("leave-lesson").textContent = "Back to course";
    if (training === "solo") {
      $("lesson-count").textContent = "Chapter 7 · Independent play";
      $("lesson-title").textContent = finished()
        ? "Round complete"
        : "Play your first full round";
      const row = finished() ? game.settle().rows[human] : null;
      $("lesson-text").textContent = row
        ? "You finished with " +
          row.cash +
          " cash, earned " +
          row.payout +
          " for paying cards and " +
          row.share +
          " from the majority bonus. Your net result is " +
          row.profit +
          " chips."
        : "You have 24 turns against the three benchmark bots. Read the book and choose your own prices. Use the market tape to track who actually traded.";
      return;
    }
    const step = lesson.current;
    $("lesson-count").textContent = step
      ? "Tutorial · " + (lesson.step + 1) + " / " + Figgie.tutorialSteps
      : "Tutorial complete";
    $("lesson-title").textContent = step?.title || "Follow the chips";
    $("lesson-text").textContent =
      step?.text ||
      "Clubs had 12 cards, so spades paid. The diamond cost 3 and paid zero. Your four spades earned 40 chips and won the 100-chip bonus. With 299 cash, you finished at 439, a net gain of 89.";
    const target =
      step?.select != null
        ? $("market").children[step.select]
        : $(step?.target || "leave-lesson");
    target.classList.add("next-control");
  }

  function printEvent(e) {
    const actor = e.type === "trade" ? e.buyer : e.actor;
    const player = (seat) => roles[seat] === "script" ? "seat-" + (seat + 1) : roles[seat];
    const line = '<li data-player="' + player(actor) + '"><b>' + name(actor) + "</b> ";
    if (e.type === "trade")
      return (
        line + "bought " +
        pip(e.suit) +
        ' from <b data-player="' + player(e.seller) + '">' +
        name(e.seller) +
        "</b> for <b>" +
        e.price +
        "</b></li>"
      );
    if (e.type === "cancel")
      return (
        line + "withdrew " +
        pip(e.suit) +
        " " +
        e.side +
        "</li>"
      );
    return (
      line +
      (e.side === "bid" ? "bid " : "offered ") +
      pip(e.suit) +
      " at <b>" +
      e.price +
      "</b></li>"
    );
  }

  function lastOrderNotice() {
    const events = game.events;
    const index = events.findLastIndex((e) => e.actor === human);
    if (index < 0) return "";
    const order = events[index];
    const card = (e) => symbols[e.suit] + " " + suits[e.suit].toLowerCase();
    const fill = (e) => {
      if (e.seller === human)
        return "You sold " + card(e) + " to " + name(e.buyer) + " for " + e.price + " chips.";
      return name(e.buyer) + " bought " + card(e) + " from " +
        name(e.seller) + " for " + e.price + " chips.";
    };
    if (order.type === "trade") return fill(order);
    if (order.type === "cancel") return "You cancelled your open orders.";

    const bid = order.side === "bid";
    const label = "Your " + (bid ? "bid" : "offer") + " for " + card(order) +
      " at " + order.price;
    for (let i = index + 1; i < events.length; i++) {
      const e = events[i];
      if (e.type === "trade") {
        if (e.suit === order.suit && (bid ? e.buyer : e.seller) === human)
          return fill(e);
        return label + " did not fill. " + fill(e) + " That trade cleared all open orders.";
      }
      if (e.type === "quote" && e.suit === order.suit && e.side === order.side)
        return label + " was replaced by " + name(e.actor) + " at " + e.price + ".";
    }
    return label + " is open. Waiting for a " + (bid ? "seller." : "buyer.");
  }

  function animateTransfer(trade, delay = 0) {
    const players = $("players");
    const center = (seat) => {
      const node = players.children[seat];
      return node.offsetLeft + node.offsetWidth / 2;
    };
    const from = center(trade.seller), to = center(trade.buyer);
    const card = document.createElement("span");
    card.className = "moving-card suit-token " + (trade.suit >= 2 ? "suit-red" : "suit-black");
    card.textContent = symbols[trade.suit];
    card.setAttribute("aria-hidden", "true");
    players.append(card);
    const frames = [
      { transform: "translateX(" + from + "px)", opacity: 0 },
      { transform: "translate(" + ((from + to) / 2) + "px, -5px)", opacity: 1 },
      { transform: "translateX(" + to + "px)", opacity: 0 },
    ];
    const flight = card.animate(frames, { duration: 800, delay, easing: "ease-in-out", fill: "backwards" });
    flight.onfinish = () => card.remove();
  }

  function showMarketChanges(book) {
    const previous = lastMarketView;
    lastMarketView = { game, book, count: game.events.length };
    const flash = $("trade-flash");
    if (previous?.game !== game) {
      clearTimeout(flashTimer);
      flash.replaceChildren();
      for (const card of document.querySelectorAll(".moving-card")) card.remove();
      return;
    }
    const changes = game.events.slice(previous.count);
    if (!changes.length) return;

    const motion = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    const { removed, trades } = Figgie.bookChanges(previous.book, changes);
    if (motion) {
      for (const { suit, side } of removed)
        $("market").children[suit].querySelector('[data-side="' + side + '"]').parentElement.animate(
          [{ backgroundColor: "#f2dbab", opacity: 0.45 }, { backgroundColor: "transparent", opacity: 1 }],
          { duration: 650, easing: "ease-out" },
        );
    }
    // Several bots can fill orders before control returns to the player.
    const featured = Figgie.featuredTrade(trades, human);
    if (!featured) return;
    const { trade, others } = featured;
    const subject = trade.seller === human ? "You sold" : name(trade.buyer) + " bought";
    const message = document.createElement("span");
    message.textContent =
      subject + " a " + suits[trade.suit].toLowerCase().slice(0, -1) + " for " + trade.price +
      (others ? " · +" + others + " more " + (others === 1 ? "trade" : "trades") : "");
    flash.replaceChildren(message);
    Figgie.colorSuits(message);
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => flash.replaceChildren(), 5000);
    // Every trade since the last render flies in order, so the motion matches the tape.
    if (motion) trades.forEach((e, i) => animateTransfer(e, i * 450));
  }

  function render() {
    const obs = game.view(human);
    renderLesson();
    $("turn").textContent = finished()
      ? "Round settled"
      : lesson
        ? "Guided deal"
        : "Your turn  " + (moves.length + 1) + " / 24";
    // Update the seat boxes in place: replacing the container would also delete
    // a card that is still flying between two seats.
    const players = $("players");
    for (const i of seats) {
      let box = players.children[i];
      if (box?.tagName !== "DIV") {
        box = document.createElement("div");
        players.insertBefore(box, players.children[i] ?? null);
      }
      box.innerHTML =
        '<span class="seat-number">Seat ' +
        (i + 1) +
        "</span>" +
        '<span class="player-name">' +
        name(i) +
        "</span><small>" +
        obs.sizes[i] +
        " cards</small>";
    }
    for (const s of seats) {
      const button = $("market").children[s],
        q = obs.book[s];
      button.setAttribute("aria-pressed", String(s === selected));
      for (const side of ["bid", "ask"]) {
        const cell = button.querySelector('[data-side="' + side + '"]');
        cell.textContent = q[side]?.price ?? "—";
        cell.title = q[side] ? name(q[side].owner) : "No order";
        button.querySelector('[data-owner="' + side + '"]').textContent = q[
          side
        ]
          ? name(q[side].owner)
          : "";
      }
    }
    $("holdings").innerHTML = seats
      .map(
        (s) =>
          '<div class="holding" aria-label="' +
          suits[s] +
          ": " +
          obs.hand[s] +
          '"><i class="' +
          (s >= 2 ? "red" : "") +
          '">' +
          symbols[s] +
          "</i><strong>" +
          obs.hand[s] +
          "</strong></div>",
      )
      .join("");
    $("cash").textContent = obs.cash;
    $("ticket").hidden = finished();
    $("ticket-title").textContent = "Trade " + symbols[selected] + " " + suits[selected].toLowerCase();
    const { bid, ask } = obs.book[selected];
    $("buy").textContent = ask ? "Buy at " + ask.price : "Buy";
    $("sell").textContent = bid ? "Sell at " + bid.price : "Sell";
    $("buy").disabled = !ask || ask.owner === human || obs.cash < ask.price;
    $("sell").disabled = !bid || bid.owner === human || !obs.hand[selected];
    $("offer").disabled = !obs.hand[selected];
    $("bid").disabled = obs.cash <= 0;
    $("cancel").disabled = !obs.book.some(
      (q) => q.bid?.owner === human || q.ask?.owner === human,
    );
    $("notice").classList.toggle("error", Boolean(error));
    $("notice").textContent = error || lastOrderNotice();
    const trades = game.events.filter((e) => e.type === "trade").length;
    $("trade-count").textContent =
      trades + " " + (trades === 1 ? "trade" : "trades");
    $("events").innerHTML =
      game.events
        .filter((e) => e.type !== "clear")
        .reverse()
        .map(printEvent)
        .join("") || "<li>Opening book. Place the first quote.</li>";
    $("events").scrollTop = 0;
    $("result").hidden = !finished();
    if (finished()) {
      const { goal, common, rows } = game.settle();
      const net = (n) => (n > 0 ? "+" + n : String(n));
      const sorted = [...rows].sort((a, b) => b.profit - a.profit);
      $("result").innerHTML =
        "<h2>Round settled · " +
        net(rows[human].profit) +
        " chips</h2>" +
        "<p>" +
        suits[common] +
        " had 12 cards. <b>" +
        suits[goal] +
        " pay.</b></p>" +
        '<table class="result-table"><thead><tr><th>Seat</th><th>Cash</th><th>Cards paid</th><th>Bonus</th><th>Net</th></tr></thead><tbody>' +
        sorted
          .map(
            (r) =>
              "<tr><td>" +
              name(r.seat) +
              "</td><td>" +
              r.cash +
              "</td><td>" +
              r.payout +
              "</td><td>" +
              r.share +
              "</td><td><b>" +
              net(r.profit) +
              "</b></td></tr>",
          )
          .join("") +
        '</tbody></table><button id="again">' +
        (training ? "Back to course" : "Deal again") +
        "</button>";
      $("again").onclick = () => {
        if (training) return leaveLesson();
        start(human);
        save();
        render();
      };
    }
    Figgie.colorSuits($("play-area"));
    showMarketChanges(obs.book);
  }

  for (const s of seats) {
    const button = document.createElement("button");
    button.className = "suit-card";
    button.innerHTML =
      '<span aria-hidden="true" class="glyph ' +
      (s >= 2 ? "red" : "") +
      '">' +
      symbols[s] +
      "</span>" +
      '<span class="suit-name">' +
      suits[s] +
      "</span>" +
      '<span class="quote-line"><small>Bid</small><span data-owner="bid"></span><b data-side="bid"></b></span>' +
      '<span class="quote-line"><small>Ask</small><span data-owner="ask"></span><b data-side="ask"></b></span>';
    button.onclick = () => {
      if (selected !== s) {
        selected = s;
        suggestPrice();
      }
      lesson?.select(s);
      error = "";
      if (training) saveLesson();
      render();
    };
    $("market").append(button);
  }
  for (const kind of ["bid", "offer", "buy", "sell"]) {
    $(kind).onclick = () => {
      const action = { kind, suit: selected };
      if (kind === "bid" || kind === "offer") {
        action.price = $("price").valueAsNumber;
        const q = game.book[selected];
        if (Number.isNaN(action.price) && Figgie.lockedSpread(q) && !lesson) {
          error =
            "The spread is closed: no price improves both the bid and the ask. Use Buy at " +
            q.ask.price + " or Sell at " + q.bid.price + ", or type your own price.";
          render();
          return;
        }
      }
      play(action);
    };
  }
  $("cancel").onclick = () => play({ kind: "cancel" });
  $("pass").onclick = () => play({ kind: "noop" });
  $("rules-button").onclick = () => $("rules").showModal();
  $("tutorial-button").onclick = showIntro;
  $("intro-table").onclick = showGame;
  $("intro-guide").onclick = () => {
    showCourse(3);
    beginTraining("guided");
  };
  $("intro-course").onclick = () => showCourse();
  $("learn").onclick = () => {
    $("rules").close();
    showIntro();
  };
  $("back-game").onclick = showGame;
  $("overview-button").onclick = showIntro;
  $("leave-lesson").onclick = leaveLesson;
  $("lesson-title").tabIndex = -1;
  $("chapter-title").tabIndex = -1;
  $("setup-button").onclick = () => {
    $("seat").value = String(human);
    $("setup").showModal();
  };
  $("keep").onclick = () => $("setup").close();
  $("setup-form").onsubmit = (event) => {
    event.preventDefault();
    start(Number($("seat").value));
    save();
    $("setup").close();
    render();
  };
  let returningPlayer = false;
  try {
    const stored = JSON.parse(sessionStorage.getItem(key));
    if (stored && seats.includes(stored.human)) {
      start(stored.human, stored.original, stored.moves);
      returningPlayer = true;
    } else start(3);
  } catch {
    start(3);
  }
  save();
  render();
  Figgie.colorSuits($("rules"));
  let restored = false;
  try {
    const saved = JSON.parse(sessionStorage.getItem(lessonKey));
    if (saved && ["guided", "solo"].includes(saved.training)) {
      course.open(saved.training === "guided" ? 3 : 6);
      beginTraining(saved.training, saved);
      restored = true;
    }
  } catch {
    if (paused) leaveLesson();
  }
  if (!restored) {
    const chapter = /^#course-(\d+)-(\d+|done)$/.exec(location.hash);
    if (chapter) showCourse(Number(chapter[1]), chapter[2] === "done" ? undefined : Number(chapter[2]));
    else if (
      location.hash === "#learn" ||
      (!returningPlayer && location.hash !== "#table")
    )
      showIntro();
  }
})();
