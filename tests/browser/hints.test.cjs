const { test } = require("node:test");
const assert = require("node:assert/strict");
require("../../table/market.js");
require("../../table/hints.js");

const { Market, priceHint, lockedSpread, bookChanges, featuredTrade } = Figgie;
const q = (bid, ask) => ({
  bid: bid == null ? null : { owner: 1, price: bid },
  ask: ask == null ? null : { owner: 2, price: ask },
});

test("price hint sits strictly inside the spread or is absent", () => {
  assert.equal(priceHint(q(null, null), 300), 1);
  assert.equal(priceHint(q(4, 8), 300), 5);
  assert.equal(priceHint(q(null, 5), 300), 1);
  // Night check regression: bid 4, ask 5 used to suggest 5, which Offer rejects.
  assert.equal(priceHint(q(4, 5), 300), null);
  assert.equal(lockedSpread(q(4, 5)), true);
  assert.equal(lockedSpread(q(4, 6)), false);
  assert.equal(lockedSpread(q(null, 1)), false);
  assert.equal(priceHint(q(null, 1), 300), null);
  assert.equal(priceHint(q(10, null), 5), null);
});

test("every hinted price posts as a new Bid and as a new Offer on the real book", () => {
  let seed = 7;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  let checked = 0;
  for (let n = 0; n < 2000; n++) {
    const bid = random() < 0.7 ? 1 + Math.floor(random() * 20) : null;
    const ask = random() < 0.7 ? (bid ?? 0) + 1 + Math.floor(random() * 6) : null;
    const hint = priceHint(q(bid, ask), 300);
    if (hint == null) continue;
    for (const kind of ["bid", "offer"]) {
      const market = new Market([[3, 2, 3, 2], [2, 3, 2, 3], [3, 2, 3, 2], [2, 3, 4, 1]]);
      if (bid != null) market.apply(1, { kind: "bid", suit: 0, price: bid });
      if (ask != null) market.apply(2, { kind: "offer", suit: 0, price: ask });
      const events = market.apply(0, { kind, suit: 0, price: hint });
      assert.equal(events.length, 1, JSON.stringify({ bid, ask, hint, kind }));
      assert.equal(events[0].type, "quote");
      checked++;
    }
  }
  assert.ok(checked > 1000);
});

test("a cell cleared by a trade and quoted again is not reported as removed", () => {
  const previous = [q(null, 16), q(null, null), q(3, null), q(null, null)];
  const events = [
    { type: "trade", buyer: 3, seller: 2, suit: 0, price: 16 },
    { type: "clear" },
    { type: "trade", buyer: 0, seller: 1, suit: 2, price: 5 },
    { type: "clear" },
    { type: "quote", actor: 2, side: "ask", suit: 2, price: 12 },
  ];
  const { removed, trades } = bookChanges(previous, events);
  assert.deepEqual(
    removed.sort((a, b) => a.suit - b.suit),
    [{ suit: 0, side: "ask" }, { suit: 2, side: "bid" }],
  );
  assert.equal(trades.length, 2);
});

test("a cancel removes the cell and a new quote restores it", () => {
  const previous = [q(5, null), q(null, null), q(null, null), q(null, null)];
  assert.deepEqual(
    bookChanges(previous, [{ type: "cancel", actor: 1, suit: 0, side: "bid", price: 5 }]).removed,
    [{ suit: 0, side: "bid" }],
  );
  assert.deepEqual(
    bookChanges(previous, [
      { type: "cancel", actor: 1, suit: 0, side: "bid", price: 5 },
      { type: "quote", actor: 2, suit: 0, side: "bid", price: 6 },
    ]).removed,
    [],
  );
});

test("the banner features the player's own trade and counts the others", () => {
  const trades = [
    { buyer: 3, seller: 2, suit: 0, price: 16 },
    { buyer: 0, seller: 1, suit: 2, price: 5 },
  ];
  assert.deepEqual(featuredTrade(trades, 3), { trade: trades[0], others: 1 });
  assert.deepEqual(featuredTrade(trades, 2), { trade: trades[0], others: 1 });
  assert.deepEqual(featuredTrade(trades, 1), { trade: trades[1], others: 1 });
  assert.equal(featuredTrade([], 0), null);
});
