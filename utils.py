from playwright.sync_api import Locator
import re

def get_tracking_model_id_from_url(url: str):
  match = re.search(r'subscribers/([a-f0-9]+)/services/sextforce/metrics/campaigns/details/([a-f0-9]+)', url)
  if match:
    return match.group(2)

def get_subscriber_id_from_url(url: str):
  match = re.search(r'subscribers/([a-f0-9]+)/', url)
  if match:
    return match.group(1)
  
def read_cell(cells: list[Locator]):
  result = {
    'subscribedAt': None,
    'userId': None,
    'userName': None,
    'timeline': None,
    'totalChargebacks': None,
    'total': None,
    'interrupted': None,
  }
  for cell in cells:
    if cell.get_attribute('data-field') == 'riskLevel':
      if cell.inner_html().strip() == '':
        result['riskLevel'] = 'No risk'
        continue
      aria_label = cell.locator('[aria-label]').get_attribute('aria-label')
      if aria_label == 'Low Risk':
        result['riskLevel'] = 'Low'
      elif aria_label == 'High Risk':
        result['riskLevel'] = 'High'
      elif aria_label == 'Very High Risk':
        result['riskLevel'] = 'Very High'
      elif aria_label == 'Extreme Risk':
        result['riskLevel'] = 'Extreme'
    elif cell.get_attribute('data-field') == 'subscribedAt':
      result['subscribedAt'] = cell.text_content()
    elif cell.get_attribute('data-field') == 'timeline':
      result['timeline'] = cell.text_content()
    elif cell.get_attribute('data-field') == 'totalChargebacks':
      result['totalChargebacks'] = cell.text_content()
    elif cell.get_attribute('data-field') == 'total':
      result['total'] = cell.text_content()
    elif cell.get_attribute('data-field') == 'interrupted':
      result['interrupted'] = cell.text_content()
    elif cell.get_attribute('data-field') == 'userId':
      result['userId'] = cell.text_content()
    elif cell.get_attribute('data-field') == 'userName':
      result['userName'] = cell.text_content()
  return result