import json
import time
import os
import re
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup, NavigableString, Tag

# --- CONFIGURATION ---
URLS_TO_SCRAPE = {
    'retail_loans': 'https://bankofmaharashtra.bank.in/retail-loans',
    'home_loan': 'https://bankofmaharashtra.bank.in/personal-banking/loans/home-loan',
    'maha_super_flexi_housing_loan': 'https://bankofmaharashtra.bank.in/maha-super-flexi-housing-loan-scheme',
    'pradhan_mantri_awas_yojana': 'https://bankofmaharashtra.bank.in/pradhan-mantri-awas-yojana-2',
    'car_loan': 'https://bankofmaharashtra.bank.in/personal-banking/loans/car-loan',
    'two_wheeler_loan': 'https://bankofmaharashtra.bank.in/mahabank-vehicle-loan-scheme-for-two-wheelers-loans',
    'second_hand_car_loan': 'https://bankofmaharashtra.bank.in/mahabank-vehicle-loan-scheme-for-second-hand-car',
    'educational_loan': 'https://bankofmaharashtra.bank.in/educational-loans',
    'gold_loan': 'https://bankofmaharashtra.bank.in/gold-loan',
    'personal_loan': 'https://bankofmaharashtra.bank.in/personal-banking/loans/personal-loan',
    'loan_against_property': 'https://bankofmaharashtra.bank.in/loan-against-property',
}

OUTPUT_DIR = "bom_loan_knowledge_base"

def setup_driver():
    chrome_options = Options()
    chrome_options.add_argument("--headless") 
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36")
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    return driver

def clean_text(text):
    """Normalizes whitespace."""
    if not text: 
        return ""
    return re.sub(r'\s+', ' ', text).strip()

def html_table_to_markdown(table_soup):
    """Converts an HTML table to a Markdown table string."""
    rows = []
    # Handle header
    headers = [clean_text(th.get_text()) for th in table_soup.find_all('th')]
    if not headers:
        # Try first row as header if no <th> tags
        first_row = table_soup.find('tr')
        if first_row:
            headers = [clean_text(td.get_text()) for td in first_row.find_all('td')]
    
    if headers:
        # Markdown Header
        header_row = "| " + " | ".join(headers) + " |"
        separator_row = "| " + " | ".join(["---"] * len(headers)) + " |"
        rows.append(header_row)
        rows.append(separator_row)

    # Handle body
    for tr in table_soup.find_all('tr'):
        # Skip if extracting header again
        cells = tr.find_all(['td'])
        if not cells: continue
        
        row_data = [clean_text(cell.get_text()) for cell in cells]
        # Ensure row matches header length (basic padding)
        if headers and len(row_data) < len(headers):
            row_data += [""] * (len(headers) - len(row_data))
            
        rows.append("| " + " | ".join(row_data) + " |")

    return "\n".join(rows)

def convert_to_markdown(soup_element):
    """
    Recursively converts HTML elements to Markdown.
    Focuses on Headers, Paragraphs, Lists, and Tables.
    """
    markdown_output = []
    
    # Define strictly useful tags to ignore noise
    useful_tags = ['h1', 'h2', 'h3', 'h4', 'h5', 'p', 'ul', 'ol', 'table', 'div']
    
    for child in soup_element.descendants:
        if child.name in useful_tags:
            
            # HEADERS
            if child.name in ['h1', 'h2', 'h3', 'h4', 'h5']:
                level = int(child.name[1])
                text = clean_text(child.get_text())
                if text:
                    markdown_output.append(f"\n{'#' * level} {text}\n")
            
            # PARAGRAPHS (Ignore empty ones)
            elif child.name == 'p':
                text = clean_text(child.get_text())
                if len(text) > 10:  # Filter out tiny snippets
                    markdown_output.append(f"{text}\n")
            
            # LISTS (Unordered)
            elif child.name == 'ul':
                for li in child.find_all('li', recursive=False):
                    text = clean_text(li.get_text())
                    if text:
                        markdown_output.append(f"* {text}")
                markdown_output.append("\n")
            
            # LISTS (Ordered)
            elif child.name == 'ol':
                for idx, li in enumerate(child.find_all('li', recursive=False), 1):
                    text = clean_text(li.get_text())
                    if text:
                        markdown_output.append(f"{idx}. {text}")
                markdown_output.append("\n")

            # TABLES
            elif child.name == 'table':
                markdown_table = html_table_to_markdown(child)
                markdown_output.append(f"\n{markdown_table}\n")
                
    # Remove duplicates (common in recursive descendants) and join
    # A simple heuristic to avoid repeating parent/child text is tricky, 
    # so we filter for unique consecutive lines in the final pass.
    return markdown_output

def extract_rag_data(driver, url, product_key):
    print(f"Scraping {product_key} form {url}...")
    driver.get(url)
    time.sleep(5) # Wait for JS
    
    soup = BeautifulSoup(driver.page_source, 'html.parser')
    
    # 1. Identify the main content container
    # Bank of Maharashtra uses specific classes for content
    content_div = soup.find('div', {'class': 'col-md-9'}) or \
                  soup.find('div', {'id': 'main-content'}) or \
                  soup.find('main') or \
                  soup.body

    # 2. Extract Title
    title = "Unknown Product"
    h1 = soup.find('h1')
    if h1:
        title = clean_text(h1.get_text())

    # 3. Process Content to Markdown
    # We traverse top-level children of content_div to build the flow
    md_lines = []
    
    # We iterate through direct children to maintain order and avoid duplication
    for element in content_div.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'ul', 'ol', 'table', 'div'], recursive=False):
        
        # If it's a container div, dive one level deeper (common in bootstrap layouts)
        if element.name == 'div':
            for sub_el in element.find_all(['h2', 'h3', 'h4', 'p', 'ul', 'ol', 'table']):
                if sub_el.name == 'table':
                    md_lines.append(html_table_to_markdown(sub_el))
                elif sub_el.name in ['ul', 'ol']:
                     for li in sub_el.find_all('li'):
                        md_lines.append(f"* {clean_text(li.text)}")
                else:
                    # Headers and Paragraphs
                    prefix = ""
                    if sub_el.name.startswith('h'):
                        prefix = "#" * int(sub_el.name[1]) + " "
                    md_lines.append(f"{prefix}{clean_text(sub_el.text)}")
        
        # If it's a direct element
        elif element.name == 'table':
            md_lines.append(html_table_to_markdown(element))
        elif element.name in ['ul', 'ol']:
            for li in element.find_all('li'):
                md_lines.append(f"* {clean_text(li.text)}")
        else:
            prefix = ""
            if element.name.startswith('h'):
                prefix = "#" * int(element.name[1]) + " "
            text = clean_text(element.text)
            if text:
                md_lines.append(f"{prefix}{text}")

    # Clean up the markdown string
    full_markdown = "\n\n".join([line for line in md_lines if line.strip()])

    # 4. Construct Final JSON Object
    data_object = {
        "id": product_key,
        "product_name": title,
        "url": url,
        "scraped_at": time.strftime("%Y-%m-%d"),
        "metadata": {
            "category": "Loan",
            "source": "Bank of Maharashtra Official Website"
        },
        "content": full_markdown  # This is what your RAG LLM will read
    }
    
    return data_object

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    driver = setup_driver()

    try:
        for key, url in URLS_TO_SCRAPE.items():
            try:
                data = extract_rag_data(driver, url, key)
                
                filename = f"{OUTPUT_DIR}/{key}.json"
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=4, ensure_ascii=False)
                    
                print(f"Saved: {filename}")
            except Exception as e:
                print(f"Failed to scrape {url}: {e}")
                
    finally:
        driver.quit()

if __name__ == "__main__":
    main()