# Zentro IT Helpdesk - Error Code Catalogue

## VPN

VPN-401: The VPN rejected your password. Check that Caps Lock is off and sign in again. After five wrong attempts the account is locked for 30 minutes.

VPN-403: Your device is not registered with the VPN. Raise a helpdesk ticket to register the device; registration takes one working day.

VPN-408: The VPN connection timed out. Your internet connection is too slow or unstable; move closer to the router or use a network cable.

VPN-412: The VPN client is out of date. Install the latest Zentro Agent from the software centre and restart the laptop.

VPN-511: Your VPN certificate has expired. Open the Zentro Agent app and click "Renew certificate". No ticket is needed.

VPN-512: Your VPN certificate was revoked by the security team. You cannot fix this yourself; call the security desk on extension 4400.

VPN-515: The VPN certificate does not match this laptop. This happens after a laptop replacement; raise a ticket asking for a new certificate.

VPN-530: You are connecting from a country where VPN access is blocked. Ask HR to approve remote work abroad; the block is lifted within two days of approval.

## Email

MAIL-421: The mail server is busy. Wait ten minutes and try again. Raise a ticket only if the problem lasts more than an hour.

MAIL-550: The recipient address does not exist. Check the spelling of the email address.

MAIL-552: Your mailbox is full. The mailbox limit is 50 GB; archive old mail to free up space.

MAIL-554: Your message was blocked because an attachment is larger than 25 MB. Share the file as a drive link instead.

MAIL-571: Your message was blocked by the data-loss filter because it appears to contain customer card numbers. Remove the data, or ask the security team for an exception.

## Printing

PRN-210: The printer is out of paper or toner. Tell the front desk; supplies are refilled within the hour.

PRN-220: The printer queue is stuck. Cancel all your print jobs from the portal and send the document again.

PRN-233: You have used your monthly colour-printing quota of 200 pages. Print in black and white, or ask your manager to raise the quota.

PRN-240: The printer driver is missing. Install "Zentro Print" from the software centre.

## Wi-Fi

WIFI-101: The Wi-Fi password is wrong. The office Wi-Fi uses your portal password, not a separate one.

WIFI-107: Your guest Wi-Fi pass has expired. Guest passes last 12 hours; ask reception for a new one.

WIFI-110: Too many devices are connected with your account. You can connect at most 3 devices at once; disconnect one and try again.

WIFI-118: Your device failed the security check because its antivirus is out of date. Update the antivirus and reconnect.

WIFI-125: The office Wi-Fi is down for maintenance. Maintenance runs on the second Saturday of each month from 10 pm to 2 am.

## Disk and Backup

DISK-031: Disk encryption is switched off on your laptop. Turn it on within 7 days, or the laptop will be blocked from the network.

DISK-044: Less than 5 GB of disk space is left. Clean up your Downloads folder; backups are paused until 10 GB is free.

DISK-052: Your backup has not completed for 14 days. Leave the laptop connected to the office network overnight.

DISK-060: The disk is reporting hardware errors. Stop using the laptop and take it to the IT desk on the 2nd floor; a replacement is issued the same day.

## Single Sign-On

SSO-300: Your sign-on session has ended. Sessions last 8 hours; sign in again.

SSO-302: Your MFA code was rejected. The clock on your phone is probably wrong; set the phone to automatic time.

SSO-310: Your account is locked after five wrong passwords. It unlocks by itself after 30 minutes, or the helpdesk can unlock it sooner.

SSO-318: You do not have access to this application. Request access in the portal; your manager must approve it.

SSO-325: Your password has expired. Reset it at password.zentro.example.

## Virtual Desktop

VDI-700: No virtual desktop is free. All 150 desktops are in use; try again in 15 minutes.

VDI-712: Your virtual desktop was shut down after 4 hours without activity. Unsaved work is lost.

VDI-720: Your virtual desktop profile is corrupt. Raise a ticket; IT rebuilds the profile in about 2 hours.

VDI-733: Copy and paste between the virtual desktop and your laptop is switched off by policy. This is not a fault.

## Code Server

GIT-801: Your SSH key is not registered with the code server. Add your public key under Profile > Keys.

GIT-803: Your push was rejected because the branch is protected. Open a merge request instead.

GIT-809: Your push was rejected because a file is larger than 100 MB. Use large-file storage for such files.

GIT-815: Your push was rejected because a password or API key was found in the commit. Remove the secret and replace it with a new one.

GIT-822: Your access token has expired. Tokens last 30 days; create a new one under Profile > Tokens.
