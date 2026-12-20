/* Each question uses its own example. Correct answers unlock the explanation. */
(() => {
  "use strict";
  const chapters = [
    {
      title: "Meet the table",
      intro:
        "Learn what you own, what everyone sees and where the prize money comes from.",
      pages: [
        {
          title: "Buy a seat",
          inQuiz: true,
          body: "Four players bring 350 chips each. Every player puts 50 into a shared pot before the first trade. Each gets ten cards.",
          visual: [
            ["Starting stack", "350"],
            ["Ante", "50"],
            ["Table pot", "200"],
          ],
          ask: "How much cash can you use for your first bid?",
          choices: ["300 chips", "350 chips", "200 chips"],
          answer: 0,
          hints: [
            "",
            "The ante has already left your stack.",
            "The pot belongs to the table until settlement.",
          ],
          why: "350 − 50 leaves 300 spendable chips. At the end, your result is measured against the original 350.",
        },
        {
          title: "Read your seat",
          body: "Your hand shows how many cards you hold of each suit. The market shows the best public quotes. The tape records orders and trades. Each seat takes one action in turn, with 24 turns per seat.",
          visual: [
            ["Your hand", "♠ 3  ♣ 2  ♥ 4  ♦ 1"],
            ["Seat 2", "10 cards"],
          ],
          ask: "Which fact can you see before trading?",
          choices: [
            "The suit Seat 2 holds most of",
            "Your own four hearts",
            "The paying suit",
          ],
          answer: 1,
          hints: [
            "Seat 2 shows a total card count. Its suit breakdown stays private.",
            "",
            "The goal is revealed at settlement.",
          ],
          why: "Your own cards are direct evidence. Quotes and trades give clues about everyone else's cards.",
        },
      ],
    },
    {
      title: "Find the paying suit",
      intro:
        "Use the long suit and its same-color partner to work out what pays.",
      pages: [
        {
          title: "Pair the suits",
          body: "Every deck has one suit of 12, two of 10 and one of 8. The 12-card suit points to its partner of the same color. Black pairs spades with clubs. Red pairs hearts with diamonds.",
          visual: [
            ["♠ Spades", "8"],
            ["♣ Clubs", "12"],
            ["♥ Hearts", "10"],
            ["♦ Diamonds", "10"],
          ],
          ask: "This example reveals the deck. Which cards pay?",
          choices: ["Clubs", "Spades", "Hearts"],
          answer: 1,
          hints: [
            "Clubs point to their black partner.",
            "",
            "Hearts belong to the red pair.",
          ],
          why: "Clubs are longest, so spades pay. Here the goal contains eight cards. In another deal it could contain ten.",
        },
        {
          title: "Separate a clue from a reveal",
          inQuiz: true,
          body: "In a new round you receive five diamonds. Someone repeatedly bids for hearts. Only the ten cards in your hand and the public tape are visible.",
          visual: [
            ["Your diamonds", "♦ ♦ ♦ ♦ ♦"],
            ["Latest bid", "♥ at 7"],
          ],
          ask: "What can you conclude?",
          choices: [
            "Hearts definitely pay",
            "Diamonds definitely pay",
            "Hearts are a candidate worth investigating",
          ],
          answer: 2,
          hints: [
            "A strong hand and a bid are both clues. You still cannot see all 40 cards.",
            "If diamonds are longest, their partner hearts pays.",
            "",
          ],
          why: "Five diamonds make a long diamond suit plausible. The bid could also reflect the buyer's hand, a resale opportunity or a mistaken belief.",
        },
      ],
    },
    {
      title: "Read the order book",
      intro:
        "Name a price, take a price and predict which orders survive a trade.",
      pages: [
        {
          title: "Bid, offer, buy, sell",
          inQuiz: true,
          body: "A bid names a buyer's price for one card. An ask is a seller's offer. The best bid is the highest buying price. The best ask is the lowest selling price.",
          visual: [
            ["♥ Best bid", "6 · Seat 2"],
            ["♥ Best ask", "9 · Seat 3"],
          ],
          ask: "You want one heart immediately. Which action executes?",
          choices: ["Bid 7", "Buy at 9", "Sell at 6"],
          answer: 1,
          hints: [
            "A bid of 7 improves the book but still needs a seller.",
            "",
            "Selling transfers a heart out of your hand.",
          ],
          why: "Buy takes the resting ask. A bid of 10 would also cross the ask and execute at 9, the resting price.",
        },
        {
          title: "Improve a quote",
          body: "The book holds one best bid and one best ask per suit. A new resting quote has to improve its side. You cannot trade with yourself.",
          visual: [
            ["♣ Best bid", "4 · Seat 3"],
            ["♣ Best ask", "8 · Seat 4"],
          ],
          ask: "Which bid becomes a new resting order?",
          choices: ["Bid 4", "Bid 8", "Bid 5"],
          answer: 2,
          hints: [
            "Matching a bid does not improve it.",
            "A bid of 8 crosses the existing ask and buys now.",
            "",
          ],
          why: "Your bid of 5 replaces the bid of 4. The ask of 8 stays available.",
        },
        {
          title: "Follow the clear",
          inQuiz: true,
          body: "A diamond trade prints at 6. Just before the trade, another player had an open spade bid at 11.",
          visual: [
            ["Last trade", "♦ at 6"],
            ["Earlier bid", "♠ at 11"],
          ],
          ask: "Can you still sell a spade at that old bid?",
          choices: [
            "Only if a new bid appears",
            "Yes, it was a different suit",
          ],
          answer: 0,
          hints: ["", "A trade clears all four books."],
          why: "The price on the tape is historical. After every trade, players must post fresh orders in every suit.",
        },
      ],
    },
    {
      title: "Make your first trades",
      intro:
        "Take a seat at a prepared table. Place an order, trade with another seat and withdraw a quote. The ticket and the matching rules are the same ones you use against the bots.",
      mode: "guided",
    },
    {
      title: "Settle a round",
      intro: "Work out the card payout, majority share and your final profit.",
      pages: [
        {
          title: "Value the majority",
          inQuiz: true,
          body: "In this separate example, eight cards pay 10 each. The pot began at 200. You hold three paying cards and each other player holds fewer.",
          visual: [
            ["Pot", "200"],
            ["Paying cards", "8 × 10"],
            ["Your holding", "3"],
          ],
          ask: "How much do you collect from the pot?",
          choices: ["30 chips", "150 chips", "120 chips"],
          answer: 1,
          hints: [
            "That covers your cards only.",
            "",
            "That is just the majority bonus.",
          ],
          why: "The per-card payouts use 80. Your majority earns the remaining 120, on top of the 30 for your cards.",
        },
        {
          title: "Split a tie",
          body: "This time there are ten paying cards. The leaders hold four each. The other two players hold one each.",
          visual: [
            ["Goal holdings", "4 · 4 · 1 · 1"],
            ["Bonus pool", "100"],
          ],
          ask: "How much does each leader receive from the pot?",
          choices: ["90 chips", "140 chips", "50 chips"],
          answer: 0,
          hints: [
            "",
            "Each tied leader gets half the bonus.",
            "That counts the bonus but misses the four cards.",
          ],
          why: "Each gets 40 for cards plus 50 for the shared bonus. If a split leaves indivisible chips, our table awards them to tied leaders in seat order.",
        },
        {
          title: "Read the settlement sheet",
          body: "You finish with 285 cash, a 40-chip card payout and a 50-chip bonus. The Net column measures the change from the chips you brought to the table.",
          visual: [
            ["Cash", "285"],
            ["Cards paid", "40"],
            ["Bonus", "50"],
          ],
          ask: "What does the Net column show?",
          choices: ["+75", "+25", "+375"],
          answer: 1,
          hints: [
            "Subtract the original 350, including the ante.",
            "",
            "375 is your final wealth. Net measures the change.",
          ],
          why: "285 + 40 + 50 = 375. Against your starting 350, that is a profit of 25.",
        },
      ],
    },
    {
      title: "Read our bots",
      intro:
        "Recognize the difference between a repeated quote, an executed trade and a race for the majority.",
      pages: [
        {
          title: "What Consensus remembers",
          body: "A rival bids for spades at 7, then reposts the same bid after the book clears. Later that rival actually buys a spade at 7.",
          visual: [
            ["Signal 1", "♠ bid 7"],
            ["Signal 2", "♠ bid 7 again"],
            ["Fill", "♠ bought at 7"],
          ],
          ask: "Which event makes that rival's signal stronger for Consensus?",
          choices: ["Posting the same bid twice", "Buying the card at 7"],
          answer: 1,
          hints: [
            "Repeated quotes replace the same signal for that player and suit.",
            "",
          ],
          why: "Consensus keeps one current signal per rival and suit. A fill carries more weight than a posted quote. Separate rivals can contribute separate evidence.",
        },
        {
          title: "Who sells matters",
          inQuiz: true,
          body: "Suppose spades pay and all holdings are known in this example. You and Seat 2 each have three. Seats 3 and 4 each have two. You can sell one spade at the same price to Seat 2 or Seat 3.",
          visual: [
            ["You", "♠ 3"],
            ["Seat 2", "♠ 3"],
            ["Seat 3", "♠ 2"],
            ["Seat 4", "♠ 2"],
          ],
          ask: "Which sale gives Seat 2 an outright lead?",
          choices: ["Sell to Seat 2", "Sell to Seat 3"],
          answer: 0,
          hints: ["", "Selling to Seat 3 leaves Seats 2 and 3 tied."],
          why: "Seat 2 goes to four if it buys from you. Counterparty values transfers for the actual buyer or seller. Hybrid weighs an immediate trade against leaving an order and learning from its fills.",
        },
      ],
    },
    {
      title: "Play a full round",
      intro:
        "Play 24 turns against Consensus, Counterparty and Hybrid with a fresh hidden deal. You choose every move. Review your cash, paying cards and bonus at the close. Finishing the round completes this chapter, whatever your profit.",
      mode: "solo",
    },
  ];
  const oldQuiz = chapters.flatMap((chapter) => chapter.pages || []);
  const retainedCount = (count) => oldQuiz.slice(0, count).filter((p) => p.inQuiz).length;
  chapters.push({
    title: "Final quiz",
    mode: "quiz",
    pages: oldQuiz.filter((p) => p.inQuiz),
  });
  const storageKey = "figgiebench.course.v3";
  const length = (c) => c.pages?.length || 1;
  const $ = (id) => document.getElementById(id);

  class Course {
    constructor(onTable) {
      this.onTable = onTable;
      this.paused = {};
      this.progress = chapters.map(() => 0);
      try {
        const current = localStorage.getItem(storageKey);
        const saved = JSON.parse(
          current || localStorage.getItem("figgiebench.course.v2") ||
            localStorage.getItem("figgiebench.course.v1"),
        );
        if (Array.isArray(saved)) {
          const quizIndex = chapters.length - 1;
          if (!current && Number.isInteger(saved[quizIndex])) {
            saved[quizIndex] = retainedCount(Math.max(0, saved[quizIndex]));
            const link = /^#course-(\d+)-(\d+)$/.exec(location.hash);
            if (link && Number(link[1]) === quizIndex) {
              const position = retainedCount(Number(link[2]));
              location.replace("#course-" + quizIndex + "-" + (position === length(chapters[quizIndex]) ? "done" : position));
            }
          }
          this.progress = chapters.map((c, i) =>
            Number.isInteger(saved[i])
              ? Math.max(0, Math.min(length(c), saved[i]))
              : 0,
          );
          if (!current) localStorage.setItem(storageKey, JSON.stringify(this.progress));
        }
      } catch {
        /* Progress remains available in this tab. */
      }
      try {
        this.paused =
          JSON.parse(sessionStorage.getItem("figgiebench.paused")) || {};
      } catch {
        /* Optional. */
      }
    }
    preserve(mode, snapshot) {
      if (snapshot) this.paused[mode] = snapshot;
      else delete this.paused[mode];
      try {
        sessionStorage.setItem(
          "figgiebench.paused",
          JSON.stringify(this.paused),
        );
      } catch {
        /* Optional. */
      }
    }
    record(chapter, count) {
      this.progress[chapter] = Math.max(this.progress[chapter], count);
      try {
        localStorage.setItem(storageKey, JSON.stringify(this.progress));
      } catch {
        /* Optional. */
      }
    }
    open(i, page) {
      this.chapter =
        i ?? this.progress.findIndex((v, n) => v < length(chapters[n]));
      if (this.chapter < 0) this.chapter = chapters.length - 1;
      if (!Number.isInteger(this.chapter) || this.chapter >= chapters.length)
        this.chapter = 0;
      this.page =
        page ??
        Math.min(
          this.progress[this.chapter],
          length(chapters[this.chapter]) - 1,
        );
      this.answered = false;
      this.summary =
        chapters[this.chapter].mode === "quiz" &&
        this.progress[this.chapter] === length(chapters[this.chapter]) &&
        page == null;
      if (
        !Number.isInteger(this.page) ||
        this.page < 0 ||
        this.page >= length(chapters[this.chapter])
      )
        this.page = 0;
      if (chapters[this.chapter].mode === "quiz")
        this.page = Math.min(this.page, this.progress[this.chapter]);
      location.replace("#course-" + this.chapter + "-" + (this.summary ? "done" : this.page));
      this.render();
    }
    completeTable(mode) {
      const i = chapters.findIndex((c) => c.mode === mode);
      this.record(i, 1);
    }
    render() {
      const c = chapters[this.chapter],
        total = chapters.length;
      const done = this.progress.filter(
        (v, i) => v === length(chapters[i]),
      ).length;
      $("course-progress").textContent =
        done + " of " + total + " chapters complete";
      $("course-nav").replaceChildren();
      chapters.forEach((chapter, i) => {
        const b = document.createElement("button");
        b.textContent =
          (this.progress[i] === length(chapter) ? "✓ " : i + 1 + ". ") +
          chapter.title;
        b.setAttribute("aria-current", i === this.chapter ? "step" : "false");
        b.onclick = () => this.open(i, i === this.chapter ? 0 : undefined);
        $("course-nav").append(b);
      });
      const quiz = c.mode === "quiz";
      const p = this.summary ? null : c.pages?.[this.page];
      $("chapter-label").textContent =
        quiz ? (p ? "Question " + (this.page + 1) + " of " + c.pages.length : "Final quiz") : "Chapter " +
        (this.chapter + 1) +
        " / " +
        total +
        (p
          ? "  ·  " +
            "Page " +
            (this.page + 1) +
            " / " +
            c.pages.length
          : "");
      $("chapter-title").textContent = p?.title || c.title;
      $("chapter-body").textContent = p?.body || c.intro;
      if (this.summary) {
        $("chapter-title").textContent =
          done === total ? "Course complete" : "Final quiz complete";
        $("chapter-body").textContent =
          "You can now return to the table.";
      }
      $("question").textContent = quiz ? p?.ask || "" : "";
      $("diagram").replaceChildren();
      for (const [label, value] of p?.visual || []) {
        const cell = document.createElement("div"),
          term = document.createElement("dt"),
          detail = document.createElement("dd");
        term.textContent = label;
        detail.textContent = value;
        cell.append(term, detail);
        $("diagram").append(cell);
      }
      $("answers").replaceChildren();
      $("feedback").textContent = !quiz && p ? p.why : "";
      if (quiz && p)
        p.choices.forEach((choice, index) => {
          const b = document.createElement("button");
          b.className = "plain";
          b.textContent = choice;
          b.onclick = () => {
            if (this.answered) return;
            const correct = index === p.answer;
            $("feedback").textContent = correct
              ? p.why
              : p.hints[index] + " Try again.";
            Figgie.colorSuits($("feedback"));
            if (!correct) return;
            this.answered = true;
            this.record(this.chapter, this.page + 1);
            for (const other of $("answers").children) other.disabled = true;
            b.classList.add("correct");
            $("continue-course").hidden = false;
            this.refreshProgress();
          };
          $("answers").append(b);
        });
      $("previous-course").disabled = this.chapter === 0 && this.page === 0;
      $("previous-course").onclick = () =>
        this.page
          ? this.open(this.chapter, this.page - 1)
          : this.open(
              this.chapter - 1,
              Math.min(
                this.progress[this.chapter - 1],
                length(chapters[this.chapter - 1]) - 1,
              ),
            );
      const next = $("continue-course");
      next.hidden = quiz && Boolean(p) && !this.answered;
      next.textContent = this.summary
        ? "Review the quiz"
        : quiz
          ? this.page + 1 === length(c)
            ? "Finish quiz"
            : "Next question →"
          : this.paused[c.mode]
            ? "Resume practice round"
            : c.mode
              ? c.mode === "solo"
                ? "Deal my final round"
                : "Open guided table"
              : "Continue →";
      next.onclick = () => {
        if (this.summary) return this.open(this.chapter, 0);
        if (c.mode && !quiz) return this.onTable(c.mode);
        this.record(this.chapter, this.page + 1);
        if (this.page + 1 < length(c)) this.open(this.chapter, this.page + 1);
        else if (quiz) this.open(this.chapter);
        else this.open(this.chapter + 1);
      };
      Figgie.colorSuits($("academy"));
    }
    refreshProgress() {
      const done = this.progress.filter(
        (v, i) => v === length(chapters[i]),
      ).length;
      $("course-progress").textContent =
        done + " of " + chapters.length + " chapters complete";
      if (this.progress[this.chapter] === length(chapters[this.chapter]))
        $("course-nav").children[this.chapter].textContent =
          "✓ " + chapters[this.chapter].title;
    }
  }
  Object.assign(Figgie, { Course });
})();
