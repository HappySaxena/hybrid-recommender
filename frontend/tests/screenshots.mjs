// Capture only editorial artwork and aggregate results for the public README.
import {chromium} from "@playwright/test";
const browser=await chromium.launch({channel:"msedge"});
try{
 const page=await browser.newPage({viewport:{width:1440,height:970},reducedMotion:"reduce"});
 const base=process.env.PLAYWRIGHT_BASE_URL||"http://127.0.0.1:10000";
 await page.goto(base);
 await page.evaluate(()=>document.fonts.ready);
 const bounds=await page.locator(".categories").boundingBox();
 await page.screenshot({path:"../docs/discover.jpg",quality:90,clip:{x:0,y:0,width:1440,height:bounds.y+bounds.height}});
 await page.goto(base+"/insights");
 await page.locator(".recharts-surface").first().waitFor();
 await page.evaluate(()=>document.fonts.ready);
 await page.waitForTimeout(450);
 await page.screenshot({path:"../docs/insights.jpg",quality:88,fullPage:true});
}finally{await browser.close()}
