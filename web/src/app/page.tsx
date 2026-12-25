import { Header } from "@/components/Header";
import { ContactSheet } from "@/components/sections/ContactSheet";
import { DryingLine } from "@/components/sections/DryingLine";
import { Hero } from "@/components/sections/Hero";
import { LightLeaks } from "@/components/sections/LightLeaks";
import { LightTable } from "@/components/sections/LightTable";
import { Limits } from "@/components/sections/Limits";
import { PullThePrint } from "@/components/sections/PullThePrint";
import { TestStrip } from "@/components/sections/TestStrip";
import { Tray } from "@/components/sections/Tray";

export default function Page() {
  return (
    <>
      <a className="skip" href="#tray">Skip to the demo</a>
      <Header />
      <main>
        <Hero />
        <Tray />
        <TestStrip />
        <PullThePrint />
        <ContactSheet />
        <LightLeaks />
        <LightTable />
        <Limits />
      </main>
      <DryingLine />
    </>
  );
}
