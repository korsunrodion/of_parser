from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, Page
from dotenv import load_dotenv
import time
from utils import read_cell, get_subscriber_id_from_url, get_tracking_model_id_from_url
from db import upsert_row

USERNAME = 'rimma142@ukr.net'
PASSWORD = 'Acer5630g'
BASE_URL = 'https://dashboard.onlystruggles.com'

load_dotenv()

g_updated = 0
g_created = 0
g_errors = 0

g_test_process = True

def process_subscriptions_table(page: Page, url: str, name: str):
  page.goto('{}{}'.format(BASE_URL, url))
  page.wait_for_load_state('networkidle')
  page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
  time.sleep(1)
  
  if len(page.locator('div', has_text='No Subscribers Found').all()) > 0:
    return
  
  updated = 0
  created = 0
  
  total_rows_el = page.locator('.MuiDataGrid-rowCount').first
  total_rows = int(total_rows_el.text_content().split(': ')[1])
  
  total_processed_rows = 0
  element = page.locator('.MuiDataGrid-virtualScroller')
  seen_names = set()
  while True:
    rows = page.get_by_role('row').all()
    for row in rows:
      total_processed_rows += 1
      cells = row.get_by_role('cell').all()
      result = read_cell(cells)
      if result['userName'] is None or result['userName'] == '' or result['userName'] in seen_names:
        continue
      seen_names.add(result['userName'])
      result['trackingModelId'] = get_tracking_model_id_from_url(url)
      result['trackingModelName'] = name
      result['modelId'] = get_subscriber_id_from_url(url)
      status = upsert_row(result)
      
      if status == 'created':
        created += 1
      elif status == 'updated':
        updated += 1

    prev = element.evaluate("el => el.scrollTop")
    element.evaluate("el => el.scrollTop += 500")
    time.sleep(0.5)
    curr = element.evaluate("el => el.scrollTop")
    if curr == prev:
      break
    
  print('[inner] updated: {} created: {}'.format(updated, created))
  print('[inner] done, total rows: {}, total processed rows: {}, total unique rows: {}\n'.format(total_rows, total_processed_rows, len(seen_names)))
  return
  
def process_trackings_list(page: Page, url: str):
  page.goto('{}/{}'.format(BASE_URL, url))
  page.wait_for_load_state('networkidle')
  
  page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
  time.sleep(1)
  
  data = []
  
  while True:
    rows = page.get_by_role('row').all()
    for row in rows:
      cells = row.get_by_role('cell').all()
      href = ''
      name = ''

      for cell in cells:
        if cell.get_attribute('data-field') == 'foreignId':
          a = cell.locator('a')
          href = a.get_attribute('href')
        if cell.get_attribute('data-field') == 'name':
          name = cell.text_content()
          
      if href == '' or name == '':
        continue
      
      data.append({
        'href': href,
        'name': name,
      })
     
    next_btn = page.locator('button[aria-label="Go to next page"]')
    if next_btn.is_disabled():
      break
    
    print('[trackings] next page')
    next_btn.click()
    time.sleep(3)
    
  print('[trackings] total: {}\n'.format(len(data)))
  for item in data:
    print(item)
    try: 
      global g_test_process
      if g_test_process or get_tracking_model_id_from_url(item['href']) == '6978fd5f07207ffe1c4626fc':
        g_test_process = True
        process_subscriptions_table(page, item['href'], item['name'])
    except Exception as e:
      global g_errors
      g_errors += 1
      print('error: {}\n'.format(e))
    
def process(page: Page):
  i = 0
  while True:
    page.goto(BASE_URL)
    page.wait_for_load_state('networkidle')
    page.locator('button[aria-label="open drawer"]').click()
    el = page.locator('#expandableMenuItem').nth(i)
    if not el:
      break
    i += 1
    el.click()
    
    page.get_by_role("button", name="Sextforce").click()
    link = page.get_by_role('link', name='Free Trial Links')
    el_url = link.get_attribute('href')
    subscriber_id = get_subscriber_id_from_url(el_url)
    if subscriber_id:
      process_trackings_list(page, 'subscribers/{}/services/sextforce/metrics/campaigns/overview'.format(subscriber_id))
    
    global g_updated
    global g_created
    print('updated: {} created: {}'.format(g_updated, g_created))
    
    g_updated = 0
    g_created = 0
    
def run():
  with sync_playwright() as p:
    context = p.chromium.launch_persistent_context(
      user_data_dir="./chrome-profile",
      headless=True,
    )
    page = context.new_page()

    page.goto('https://dashboard.onlystruggles.com/')
    page.wait_for_load_state('networkidle')
    
    if len(page.locator('button', has_text='Sign in').all()) > 0:
      page.locator('#amplify-id-0').fill(USERNAME)
      page.locator('#amplify-id-2').fill(PASSWORD)
      page.locator('button[type="submit"]').click()
      page.wait_for_load_state('networkidle')
      time.sleep(5)

    page.evaluate("localStorage.setItem('sextforceMetricsCampaignsOverviewSelectorType', 'true')")

    try:
      process(page)
      # process_subscriptions_table(page, '/subscribers/69d3e9c99e4b97439717e5ac/services/sextforce/metrics/campaigns/details/69d7c6efd58a40a7dd2b864d', '@GgSwapMaster')
      # process_trackings_list(page, 'subscribers/69d3e9c99e4b97439717e5ac/services/sextforce/metrics/campaigns/overview')
    except KeyboardInterrupt:
      print('interrupted')
    finally:
      try:
        context.close()
      except Exception:
        pass

    global g_errors
    print('errors: {}\n'.format(g_errors))

if __name__ == '__main__':
  run()
