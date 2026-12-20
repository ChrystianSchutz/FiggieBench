/* A short, fixed lesson. Every example order passes through the normal market. */
(() => {
  "use strict";
  const hands = [
    [3, 2, 4, 1],
    [3, 3, 2, 2],
    [2, 4, 1, 3],
    [2, 3, 1, 4],
  ];
  const steps = [
    {
      title: "Read your hand",
      text: "You hold three spades. The paying suit is hidden. Select Spades on the green table to prepare a one-card order.",
      target: "spades",
      select: 0,
    },
    {
      title: "Name your buying price",
      text: "Enter 5 in Your price and press Bid. This commits five chips only if someone sells you a spade.",
      target: "bid",
      action: { kind: "bid", suit: 0, price: 5 },
      replies: [
        { kind: "sell", suit: 0 },
        { kind: "bid", suit: 2, price: 7 },
        { kind: "noop" },
      ],
    },
    {
      title: "One trade clears all four suits",
      text: "Seat 2 sold you a spade for 5. You now hold four spades and 295 chips. That trade removed every open bid and ask, even in other suits. The heart bid at 7 appeared after the trade. Select Hearts.",
      target: "hearts",
      select: 2,
    },
    {
      title: "Take a resting bid",
      text: "Press Sell at 7 to sell one heart immediately to Seat 3. Watch your cash rise and the book clear again.",
      target: "sell",
      action: { kind: "sell", suit: 2 },
    },
    {
      title: "Leave an offer",
      text: "Keep Hearts selected. Enter 9 and press Offer. A resting offer stays in the book until someone trades, improves the price or you withdraw it.",
      target: "offer",
      action: { kind: "offer", suit: 2, price: 9 },
    },
    {
      title: "Withdraw your order",
      text: "Nobody took your offer. Press Cancel my orders. Withdrawing it leaves your cards and cash untouched.",
      target: "cancel",
      action: { kind: "cancel" },
      replies: [
        { kind: "offer", suit: 3, price: 3 },
        { kind: "noop" },
        { kind: "noop" },
      ],
    },
    {
      title: "Find a seller",
      text: "Seat 2 offered a diamond at 3. Select Diamonds to inspect the ask.",
      select: 3,
    },
    {
      title: "Buy at the ask",
      text: "Press Buy at 3. You receive one diamond and pay exactly three chips. You can decide whether it was worth buying when the goal is revealed.",
      target: "buy",
      action: { kind: "buy", suit: 3 },
    },
    {
      title: "Close the practice round",
      text: "Pass your last turn to reveal the paying suit. Look for the card payout and the separate majority bonus in the settlement.",
      target: "pass",
      action: { kind: "noop" },
    },
  ];
  class Tutorial {
    constructor() {
      this.step = 0;
    }
    get current() {
      return steps[this.step];
    }
    get done() {
      return this.step === steps.length;
    }
    select(suit) {
      if (this.current?.select === suit) this.step++;
    }
    play(action, advance) {
      const step = this.current;
      if (
        !step?.action ||
        !Object.entries(step.action).every(([k, v]) => action[k] === v)
      )
        throw Error(step?.text || "The lesson is complete.");
      advance(0, action);
      const replies = step.replies || [
        { kind: "noop" },
        { kind: "noop" },
        { kind: "noop" },
      ];
      replies.forEach((reply, i) => advance(i + 1, reply));
      this.step++;
    }
  }
  Object.assign(Figgie, {
    Tutorial,
    tutorialHands: hands,
    tutorialSteps: steps.length,
  });
})();
