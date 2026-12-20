/* Read compact reference games from stdin. Replay the Python actions on the JS book
 * so that any policy mismatch is tested at exactly the same information set. */
const fs = require("node:fs");
const assert = require("node:assert/strict");
require("../../table/market.js");
require("../../table/valuation.js");
require("../../table/bots.js");
const { Market, Bot, suits } = Figgie;
let checked = 0;
const differences = [];
for (const g of JSON.parse(fs.readFileSync(0, "utf8"))) {
  const market = new Market(g.hands);
  const bots = g.roles.map((role, i) =>
    role ? new Bot(role, market.view(i)) : null,
  );
  for (const [actor, raw] of g.moves) {
    const action = { kind: raw.type };
    if (raw.suit != null)
      action.suit = suits.indexOf(
        raw.suit[0].toUpperCase() + raw.suit.slice(1),
      );
    if (raw.price != null) action.price = raw.price;
    if (raw.side != null) action.side = raw.side;
    const bot = bots[actor];
    if (bot) {
      checked++;
      let expectedEdge = action.kind === "noop" ? 0 : -Infinity;
      let bestEdge = 0;
      const choice = bot.act(market.view(actor), (score, kind, suit, price) => {
        bestEdge = Math.max(bestEdge, score);
        if (
          kind === action.kind &&
          suit === action.suit &&
          price === action.price
        )
          expectedEdge = Math.max(expectedEdge, score);
      });
      if (JSON.stringify(choice) !== JSON.stringify(action)) {
        const edgeGap = bestEdge - expectedEdge;
        assert.ok(
          edgeGap < 1e-9,
          JSON.stringify({
            game: g.id,
            turn: market.turn,
            choice,
            action,
            edgeGap,
          }),
        );
        differences.push({
          game: g.id,
          turn: market.turn,
          role: bot.kind,
          choice,
          action,
          edgeGap,
        });
      }
    }
    for (const event of market.apply(actor, action))
      for (const b of bots) b?.observe(event);
    market.turn++;
  }
  assert.deepEqual(
    market.settle().rows.map((r) => r.profit),
    g.profits,
  );
}
console.log(
  JSON.stringify({
    checked,
    mismatches: differences.length,
    examples: differences.slice(0, 5),
  }),
);
