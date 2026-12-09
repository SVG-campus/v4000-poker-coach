import PokerCoachApp, { V4000OutputsData } from "@/components/PokerCoachApp";
import rawOutputs from "@/data/v4000_poker_outputs.json";

export default function HomePage() {
  const data = rawOutputs as unknown as V4000OutputsData;
  return <PokerCoachApp data={data} />;
}
