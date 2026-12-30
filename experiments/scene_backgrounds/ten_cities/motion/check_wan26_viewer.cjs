const {chromium}=require("playwright"),assert=require("node:assert/strict")
;(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.HOME+'/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell'})
 try{
 const p=await browser.newPage({viewport:{width:1440,height:940}})
 const errors=[];p.on('pageerror',e=>errors.push(e.message))
 await p.goto('file://'+process.cwd()+'/index.html')
 const wait=async()=>p.waitForFunction(()=>!loading&&!v.seeking&&v.readyState>=2&&v.videoWidth===1920&&v.duration===5,null,{timeout:7500})
 await wait()
 await p.locator('#slider').fill('60');await wait()
 for (const key of '345621'){
  await p.keyboard.press(key);await wait()
  const [id,t,h]=await p.evaluate(()=>[current,v.currentTime,v.videoHeight])
  assert.equal(id,+key);assert.equal(h,1080);assert.ok(Math.abs(t-2.5)<.015)
 }
 await p.keyboard.press('ArrowRight');await wait()
 assert.ok(await p.evaluate(()=>Math.abs(v.currentTime-61/24)<.01))
 await p.click('#speed');await p.click('#play')
 await p.waitForFunction(()=>v.currentTime>2.65,null,{timeout:3000})
 await p.keyboard.press('2');await wait()
 await p.waitForFunction(()=>v.currentTime>2.8&&!v.paused,null,{timeout:3000})
 await p.keyboard.press(' ')
 assert.ok(await p.evaluate(()=>v.paused&&v.playbackRate===.5))
 assert.equal(errors.length,0)
 console.log('All six clips, matching frames, navigation, speed and playback OK')
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exit(1)})
